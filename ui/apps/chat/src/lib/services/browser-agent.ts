import { type AgentCore, createAgentCore } from './agent-core.ts';
import type {
	HarnessEvent,
	InferenceClient,
	LlmTimings,
	LlmTotals,
	Message,
	PartialToolCall,
	RunOptions,
	RunTimings,
	Tool,
	ToolCall,
	ToolContext,
	ToolResult,
	TurnStats
} from '@ggml-org/llama-harness';
import { AgentInput as Input, AgentOutput as Output } from '#lib/enums/agent-core.enums.ts';
import { BuiltInTool } from '#lib/enums/tools.enums.ts';
import { createAsyncQueue } from '#lib/utils/async-queue.ts';

function totals(previous: Partial<LlmTotals> = {}, current: LlmTimings = {}): LlmTotals {
	return {
		predicted_ms: (previous.predicted_ms ?? 0) + (current.predicted_ms ?? 0),
		predicted_n: (previous.predicted_n ?? 0) + (current.predicted_n ?? 0),
		prompt_ms: (previous.prompt_ms ?? 0) + (current.prompt_ms ?? 0),
		prompt_n: (previous.prompt_n ?? 0) + (current.prompt_n ?? 0)
	};
}

type BrowserOptions = RunOptions & {
	approve(call: ToolCall): Promise<boolean>;
	exploreTool?(name: string): boolean;
};

async function runSubagent(
	client: InferenceClient,
	messages: Message[],
	tools: Tool[],
	options: BrowserOptions,
	call: ToolCall,
	context: ToolContext
): Promise<ToolResult> {
	const { prompt, type } = JSON.parse(call.function.arguments);

	if ((type !== 'explore' && type !== 'general') || typeof prompt !== 'string' || !prompt.trim())
		throw new Error('Expected a non-empty prompt and type explore or general');

	const selected = tools.filter(({ definition }) => {
		const name = definition.function.name;

		return name !== BuiltInTool.SUBAGENT && (type === 'general' || options.exploreTool?.(name));
	});
	const history: Message[] = [
		...messages.filter((message) => message.role === 'system'),
		{ content: prompt, role: 'user' }
	];
	const core = await createAgentCore();

	let answer = '';
	let progress = '';

	try {
		for await (const event of runBrowserAgent(core, client, history, selected, context.signal, {
			approve: options.approve,
			interrupted: options.interrupted,
			maxTurns: Math.min(options.maxTurns || 12, 12)
		})) {
			if (event.type === 'tool_call') {
				progress += `${event.toolCall.function.name}\n`;
				context.update(progress);
			}

			if (event.type === 'message' && event.final) answer = event.content;

			if (event.type === 'error') throw event.error;

			if (event.type === 'done') {
				if (event.reason === 'complete' && answer) return { content: answer };

				throw new Error(`Subagent returned no complete answer: ${event.reason}`);
			}
		}

		throw new Error('Subagent stopped');
	} finally {
		core.free();
	}
}

export async function* runBrowserAgent(
	core: AgentCore,
	client: InferenceClient,
	messages: Message[],
	tools: Tool[],
	signal: AbortSignal | undefined,
	options: BrowserOptions
): AsyncGenerator<HarnessEvent> {
	const inputs = createAsyncQueue<() => void>();
	const stats: RunTimings = {
		llm: totals(),
		perTurn: [],
		toolCalls: [],
		toolCallsCount: 0,
		toolsMs: 0,
		turns: 0
	};

	let history = [...messages];
	let last: LlmTimings | undefined;
	let turn: TurnStats;
	let started = 0;
	let result: ToolResult | undefined;
	let failure: Error | undefined;
	let sess = 0;

	const timings = () => (stats.toolCallsCount ? { ...last, agentic: stats } : last);
	const cancel = () => inputs.push(() => core.push(Input.CANCEL, { sess }));
	// TODO @ngxson : send steering messages to the core inbox instead of interrupting the run
	const interrupt = () => {
		if (options.interrupted?.()) core.push(Input.INTERRUPT, { sess });
	};

	async function infer(re: number) {
		let calls: PartialToolCall[] = [];

		try {
			history = (await options.prepareTurn?.(history, signal)) ?? history;

			if (signal?.aborted) return;

			for await (const event of client.stream({
				messages: history,
				signal,
				tools: tools.map((t) => t.definition)
			})) {
				if (signal?.aborted) return;

				let json: unknown;

				switch (event.type) {
					case 'text':
						json = { choices: [{ delta: { content: event.delta } }] };

						break;
					case 'reasoning':
						json = { choices: [{ delta: { reasoning_content: event.delta } }] };

						break;
					case 'model':
						json = { model: event.model };

						break;
					case 'completion_id':
						json = { id: event.id };

						break;
					case 'timings':
						json = { prompt_progress: event.progress, timings: event.timings };

						break;
					case 'finish':
						json = { choices: [{ finish_reason: event.reason }] };

						break;
					case 'tool_calls': {
						const delta = event.toolCalls.map((call, index) => ({
							function: {
								arguments: call.function?.arguments?.slice(
									calls[index]?.function?.arguments?.length ?? 0
								),
								name: call.function?.name?.slice(calls[index]?.function?.name?.length ?? 0)
							},
							id: call.id,
							index
						}));

						calls = event.toolCalls;
						json = { choices: [{ delta: { tool_calls: delta } }] };

						break;
					}
				}
				inputs.push(() => core.push(Input.INF_CHUNK, { json, re }));
			}
			inputs.push(() => {
				interrupt();
				core.push(Input.INF_END, { re });
			});
		} catch (error) {
			failure = error instanceof Error ? error : new Error(String(error));
			inputs.push(() => core.push(Input.INF_END, { json: { message: failure?.message }, re }));
		}
	}

	async function execute(re: number, call: ToolCall) {
		const tool = tools.find((t) => t.definition.function.name === call.function.name);

		let previous = '';

		try {
			if (!tool) throw new Error(`Unknown tool: ${call.function.name}`);

			const context: ToolContext = {
				signal,
				update(content) {
					const raw = content.slice(previous.length);

					previous = content;
					inputs.push(() => core.push(Input.TOOL_CHUNK, { raw, re }));
				}
			};

			result =
				call.function.name === BuiltInTool.SUBAGENT && options.exploreTool
					? await runSubagent(client, history, tools, options, call, context)
					: await tool.execute(call, context);
		} catch (error) {
			result = { content: String(error), isError: true };
		}
		inputs.push(() => {
			interrupt();
			core.push(Input.TOOL_END, {
				json: { is_error: !!result?.isError },
				raw: result?.content,
				re
			});
		});
	}

	try {
		sess = core.push(Input.NEW, {
			json: {
				config: {
					ask_permission: true,
					max_turns: options.maxTurns,
					tools: tools.map(({ definition }) => ({ definition }))
				}
			}
		});
		inputs.push(() => core.push(Input.RUN, { sess }));
		signal?.addEventListener('abort', cancel, { once: true });

		if (signal?.aborted) cancel();

		let call: ToolCall;

		for await (const apply of inputs) {
			apply();
			for (let event; (event = core.tick()); ) {
				const { id, json, raw, type } = event;

				switch (type) {
					case Output.INF_REQ:
						void infer(id);

						break;
					case Output.UI_REQ: {
						const allowed = await options.approve(json.tool_call);

						if (!signal?.aborted)
							core.push(Input.UI_ANSWER, {
								json: { option_id: allowed ? 'allow_once' : 'reject_once', outcome: 'selected' },
								re: id
							});

						break;
					}
					case Output.TOOL_REQ:
						if (!signal?.aborted) void execute(id, call!);

						break;
					case Output.TURN_START:
						stats.turns++;
						last = undefined;
						turn = { llm: totals(), toolCalls: [], toolsMs: 0, turn: stats.turns };
						yield { turn: stats.turns, type: 'turn_start' };

						break;
					case Output.TEXT:
						yield { delta: raw, type: 'text' };

						break;
					case Output.REASONING:
						yield { delta: raw, type: 'reasoning' };

						break;
					case Output.TOOL_CALL_DELTA:
						yield { toolCalls: json.tool_calls, type: 'tool_call_delta' };

						break;
					case Output.MODEL:
						yield { model: json.model, type: 'model' };

						break;
					case Output.COMPLETION_ID:
						yield { id: json.id, type: 'completion_id' };

						break;
					case Output.TIMINGS:
						if (json.timings) last = json.timings;

						yield {
							llm: totals(stats.llm, last),
							progress: json.progress,
							timings: json.timings,
							type: 'timings'
						};

						break;
					case Output.MESSAGE:
						turn!.llm = totals({}, last);
						stats.llm = totals(stats.llm, last);
						stats.perTurn.push(turn!);
						history.push({
							content: json.content || undefined,
							reasoning_content: json.reasoning,
							role: 'assistant',
							tool_calls: json.tool_calls
						});
						yield {
							content: json.content,
							final: json.final,
							reasoning: json.reasoning,
							timings: json.final ? timings() : last,
							toolCalls: json.tool_calls,
							type: 'message'
						};

						if (json.final && last && !failure) yield { timings: timings()!, type: 'turn_end' };

						break;
					case Output.TOOL_CALL:
						call = json.tool_call;
						started = Date.now();
						result = undefined;
						yield { toolCall: call, type: 'tool_call' };

						break;
					case Output.TOOL_UPDATE:
						yield { content: raw, toolCall: json.tool_call, type: 'tool_update' };

						break;
					case Output.TOOL_RESULT: {
						if (signal?.aborted) break;

						const toolCall: ToolCall = json.tool_call;
						const value: ToolResult = {
							...(!json.skipped && result),
							content: json.result.content,
							isError: json.result.is_error
						};

						if (!json.skipped) {
							const duration = Math.round(value.durationMs ?? Date.now() - started);
							const timing = {
								duration_ms: duration,
								endedAt: Date.now(),
								id: toolCall.id,
								name: toolCall.function.name,
								startedAt: started,
								success: !value.isError
							};

							stats.toolCalls.push(timing);
							stats.toolCallsCount++;
							stats.toolsMs += duration;
							turn!.toolCalls.push(timing);
							turn!.toolsMs += duration;
						}

						history.push({
							content: value.parts?.length
								? [{ text: value.content, type: 'text' }, ...value.parts]
								: value.content,
							role: 'tool',
							tool_call_id: toolCall.id
						});
						yield { result: value, skipped: json.skipped, toolCall, type: 'tool_result' };

						break;
					}
					case Output.TURN_END:
						yield { timings: timings() ?? {}, type: 'turn_end' };

						break;
					case Output.DONE:
						if (
							json.reason === 'turn_limit' &&
							(await options.onTurnLimit?.(signal)) &&
							!signal?.aborted
						) {
							core.push(Input.RUN, { sess });

							break;
						}

						yield { reason: json.reason, timings: timings(), type: 'done' };

						return;
					case Output.INPUT_ERROR:
					case Output.ERROR:
						yield { error: failure ?? new Error(json.message), timings: timings(), type: 'error' };

						return;
				}
			}
		}
	} finally {
		signal?.removeEventListener('abort', cancel);
		inputs.close();
	}
}
