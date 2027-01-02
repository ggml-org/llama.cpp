import { COMPACTION } from '#lib/constants/index.ts';
import { AttachmentType, MessageRole, MessageType } from '#lib/enums/index.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import {
	canCompactMessages,
	compactionCut,
	compactionThreshold,
	compactionTokensBefore,
	contextTokensOf,
	estimateTokens,
	keptSteps,
	overflowKeptSteps,
	shouldAutoCompact,
	sliceAtLastCompaction,
	toolActivityOf
} from '#lib/utils/index.ts';
import { describe, expect, it } from 'vitest';

const CONV_ID = 'conv';

function makeMessage(
	id: string,
	role: MessageRole,
	content: string,
	type: MessageType = MessageType.TEXT
): DatabaseMessage {
	return {
		children: [],
		content,
		convId: CONV_ID,
		id,
		parent: null,
		role,
		timestamp: 0,
		type
	} as DatabaseMessage;
}

function makeCompactionNode(id: string, summary: string, kept?: number): DatabaseMessage {
	return { ...makeMessage(id, MessageRole.USER, summary, MessageType.COMPACTION), kept };
}

function withTimings(
	message: DatabaseMessage,
	timings: { cache_n?: number; predicted_n?: number; prompt_n?: number }
): DatabaseMessage {
	return { ...message, timings } as DatabaseMessage;
}

describe('sliceAtLastCompaction', () => {
	it('returns the list unchanged when no compaction node is present', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello')
		];

		expect(sliceAtLastCompaction(messages)).toBe(messages);
	});

	it('drops messages before the boundary and keeps the system prefix', () => {
		const system = makeMessage('s1', MessageRole.SYSTEM, 'be brief', MessageType.SYSTEM);
		const messages = [
			system,
			makeMessage('u1', MessageRole.USER, 'old question'),
			makeMessage('a1', MessageRole.ASSISTANT, 'old answer'),
			makeCompactionNode('c1', 'summary'),
			makeMessage('u2', MessageRole.USER, 'new question')
		];
		const sliced = sliceAtLastCompaction(messages);

		expect(sliced.map((m) => m.id)).toEqual(['s1', 'c1', 'u2']);
		expect(sliced[0]).toBe(system);
	});

	it('frames the compaction node content without mutating the original', () => {
		const node = makeCompactionNode('c1', 'summary text');
		const messages = [makeMessage('u1', MessageRole.USER, 'question'), node];
		const sliced = sliceAtLastCompaction(messages);
		const framed = COMPACTION.CONTEXT_TEMPLATE.replace(
			COMPACTION.SUMMARY_PLACEHOLDER,
			() => 'summary text'
		);

		expect(sliced[0].content).toBe(framed);
		expect(sliced[0].role).toBe(MessageRole.USER);
		expect(node.content).toBe('summary text');
	});

	it('frames a summary as written, whatever it holds', () => {
		const summary = "echo $HOME $& $$ $'";
		const sliced = sliceAtLastCompaction([makeCompactionNode('c1', summary)]);
		const [before, after] = COMPACTION.CONTEXT_TEMPLATE.split(COMPACTION.SUMMARY_PLACEHOLDER);

		expect(sliced[0].content).toBe(before + summary + after);
	});

	it('slices at the last boundary when the branch was compacted twice', () => {
		const messages = [
			makeCompactionNode('c1', 'first summary'),
			makeMessage('u1', MessageRole.USER, 'question'),
			makeMessage('a1', MessageRole.ASSISTANT, 'answer'),
			makeCompactionNode('c2', 'second summary'),
			makeMessage('u2', MessageRole.USER, 'follow-up')
		];
		const sliced = sliceAtLastCompaction(messages);

		expect(sliced.map((m) => m.id)).toEqual(['c2', 'u2']);
	});

	it('ignores an empty node left by an interrupted compaction', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'question'),
			makeMessage('a1', MessageRole.ASSISTANT, 'answer'),
			makeCompactionNode('c1', '')
		];

		expect(sliceAtLastCompaction(messages)).toBe(messages);
	});
});

describe('toolActivityOf', () => {
	const withCalls = (id: string, ...calls: [string, object][]): DatabaseMessage => ({
		...makeMessage(id, MessageRole.ASSISTANT, ''),
		toolCalls: JSON.stringify(
			calls.map(([name, args], i) => ({
				function: { arguments: JSON.stringify(args), name },
				id: `${id}_${i}`,
				type: 'function'
			}))
		)
	});

	it('carries what the earlier compaction recorded and adds the calls since', () => {
		const earlier = {
			...makeCompactionNode('c1', 'summary'),
			toolActivity: toolActivityOf([withCalls('a0', ['read_file', { path: 'a.ts' }])])
		};
		const activity = toolActivityOf([
			earlier,
			withCalls('a1', ['edit_file', { path: 'a.ts' }], ['read_file', { path: 'b.ts' }]),
			withCalls('a2', ['exec_shell_command', { command: 'npm test' }])
		]);

		expect(activity).toMatchObject({
			commands: ['npm test'],
			modified: ['a.ts'],
			read: ['b.ts']
		});
	});

	it('lists paths relative to the directory each call ran in', () => {
		const result = {
			...makeMessage('t1', MessageRole.TOOL, 'contents'),
			toolCallId: 'a1_0',
			toolCwd: '/work/repo/'
		};
		const activity = toolActivityOf([
			withCalls('a1', ['read_file', { path: '/work/repo/src/a.ts' }]),
			result,
			withCalls('a2', ['read_file', { path: '/other/b.ts' }])
		]);

		expect(activity.read).toEqual(['src/a.ts', '/other/b.ts']);
	});

	it("takes the conversation's directory for a call whose result has none", () => {
		const activity = toolActivityOf([withCalls('a1', ['read_file', { path: '~/repo/src/a.ts' }])], {
			cwd: '/home/me/repo',
			home: '/home/me'
		});

		expect(activity.read).toEqual(['src/a.ts']);
	});

	it('follows the summary the model reads', () => {
		const node = {
			...makeCompactionNode('c1', 'summary'),
			toolActivity: toolActivityOf([withCalls('a1', ['read_file', { path: 'a.ts' }])])
		};
		const [framed] = sliceAtLastCompaction([node]);

		expect(framed.content).toContain('summary\n\nTool activity so far:\n- Files read: a.ts');
	});
});

describe('sliceAtLastCompaction with kept steps', () => {
	const ids = (messages: DatabaseMessage[]) => messages.map((m) => m.id);

	it('keeps the last steps before the node, a tool result with its call', () => {
		const messages = [
			makeMessage('s1', MessageRole.SYSTEM, 'be brief', MessageType.SYSTEM),
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'calling'),
			makeMessage('t1', MessageRole.TOOL, 'result'),
			makeMessage('u2', MessageRole.USER, 'second'),
			makeMessage('a2', MessageRole.ASSISTANT, 'answer'),
			makeCompactionNode('c1', 'summary', 3),
			makeMessage('u3', MessageRole.USER, 'next')
		];

		expect(ids(sliceAtLastCompaction(messages))).toEqual([
			's1',
			'c1',
			'a1',
			't1',
			'u2',
			'a2',
			'u3'
		]);
	});

	it('counts the kept steps across an older node, which it drops', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'one'),
			makeCompactionNode('c1', 'first summary', 1),
			makeMessage('u2', MessageRole.USER, 'second'),
			makeMessage('a2', MessageRole.ASSISTANT, 'two'),
			makeCompactionNode('c2', 'second summary', 3),
			makeMessage('u3', MessageRole.USER, 'next')
		];

		expect(ids(sliceAtLastCompaction(messages))).toEqual(['c2', 'a1', 'u2', 'a2', 'u3']);
	});

	it('keeps every step when it keeps more than there are, and none without kept', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'first'),
			makeMessage('a1', MessageRole.ASSISTANT, 'one'),
			makeCompactionNode('c1', 'summary', 9)
		];

		expect(ids(sliceAtLastCompaction(messages))).toEqual(['c1', 'u1', 'a1']);
		expect(
			ids(sliceAtLastCompaction([...messages.slice(0, 2), makeCompactionNode('c1', 's')]))
		).toEqual(['c1']);
	});
});

describe('compactionCut', () => {
	const view = [
		makeMessage('s1', MessageRole.SYSTEM, 'be brief', MessageType.SYSTEM),
		makeMessage('u1', MessageRole.USER, 'first'),
		makeMessage('a1', MessageRole.ASSISTANT, 'calling'),
		makeMessage('t1', MessageRole.TOOL, 'result'),
		makeMessage('u2', MessageRole.USER, 'second'),
		makeMessage('a2', MessageRole.ASSISTANT, 'answer')
	];

	it('cuts before the preserved steps, never between a call and its result', () => {
		expect(compactionCut(view, 2)).toBe(4);
		expect(compactionCut(view, 3)).toBe(2);
		expect(compactionCut(view, 0)).toBe(view.length);
	});

	it('cuts nowhere when no step lies before the preserved ones', () => {
		expect(compactionCut(view, 4)).toBeNull();
		expect(compactionCut(view, 5)).toBeNull();
	});

	it('leaves the preserved steps as the model reads them once compacted', () => {
		const cut = compactionCut(view, 2)!;
		const compacted = sliceAtLastCompaction([...view, makeCompactionNode('c1', 'summary', 2)]);

		expect(compacted.slice(2)).toEqual(view.slice(cut));
		expect(compacted.slice(0, 2).map((m) => m.id)).toEqual(['s1', 'c1']);
	});
});

describe('canCompactMessages', () => {
	it('rejects a branch with no step before the preserved ones', () => {
		expect(canCompactMessages([makeMessage('u1', MessageRole.USER, 'hi')], 1)).toBe(false);
	});

	it('accepts a branch with a step before the preserved ones', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello')
		];

		expect(canCompactMessages(messages, 1)).toBe(true);
		expect(canCompactMessages(messages, 2)).toBe(false);
	});

	it('rejects a branch with nothing new since the last compaction', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello'),
			makeCompactionNode('c1', 'summary', 1)
		];

		expect(canCompactMessages(messages, 1)).toBe(false);
	});

	it('accepts a compacted branch once a new step exists past the preserved ones', () => {
		const messages = [
			makeCompactionNode('c1', 'summary'),
			makeMessage('u1', MessageRole.USER, 'next'),
			makeMessage('a1', MessageRole.ASSISTANT, 'reply')
		];

		expect(canCompactMessages(messages, 1)).toBe(true);
	});

	it('accepts a branch whose trailing compaction node is empty', () => {
		const messages = [
			makeMessage('u1', MessageRole.USER, 'hi'),
			makeMessage('a1', MessageRole.ASSISTANT, 'hello'),
			makeCompactionNode('c1', '')
		];

		expect(canCompactMessages(messages, 1)).toBe(true);
	});
});

describe('compactionTokensBefore', () => {
	it('reports the context the branch carried before the compaction', () => {
		const previous = withTimings(makeMessage('a1', MessageRole.ASSISTANT, 'hello'), {
			cache_n: 200,
			predicted_n: 118,
			prompt_n: 42000
		});
		const node = makeCompactionNode('c1', 'summary');

		expect(compactionTokensBefore([previous, node], node)).toBe(42318);
	});

	it('ignores the node own stamped timings', () => {
		const previous = withTimings(makeMessage('a1', MessageRole.ASSISTANT, 'hello'), {
			prompt_n: 42000
		});
		const node = withTimings(makeCompactionNode('c1', 'summary'), { prompt_n: 3204 });

		expect(compactionTokensBefore([previous, node], node)).toBe(42000);
	});

	it('reports nothing while no message ahead of the node is stamped', () => {
		const previous = makeMessage('a1', MessageRole.ASSISTANT, 'hello');
		const node = withTimings(makeCompactionNode('c1', 'summary'), { prompt_n: 3204 });

		expect(compactionTokensBefore([previous, node], node)).toBeNull();
	});

	it('reports nothing when the node is the first message', () => {
		expect(
			compactionTokensBefore(
				[makeCompactionNode('c1', 'summary')],
				makeCompactionNode('c1', 'summary')
			)
		).toBeNull();
	});

	it('falls back to the previous compaction node when no turn follows it', () => {
		const earlier = withTimings(makeCompactionNode('c0', 'older'), { prompt_n: 2800 });
		const node = makeCompactionNode('c1', 'summary');

		expect(compactionTokensBefore([earlier, node], node)).toBe(2800);
	});
});

describe('contextTokensOf', () => {
	it('measures the branch as the turn that last reported', () => {
		const turn = withTimings(makeMessage('a1', MessageRole.ASSISTANT, 'hello'), {
			cache_n: 200,
			predicted_n: 118,
			prompt_n: 42000
		});

		expect(contextTokensOf([turn])).toBe(42318);
	});

	it('counts a stamped compaction node as the size the branch holds', () => {
		const turn = withTimings(makeMessage('a1', MessageRole.ASSISTANT, 'hello'), {
			prompt_n: 42000
		});
		const node = withTimings(makeCompactionNode('c1', 'summary'), { prompt_n: 3204 });

		expect(contextTokensOf([turn, node])).toBe(3204);
	});

	it('knows nothing after a compaction that was not measured yet', () => {
		const turn = withTimings(makeMessage('a1', MessageRole.ASSISTANT, 'hello'), {
			prompt_n: 42000
		});

		expect(contextTokensOf([turn, makeCompactionNode('c1', 'summary')])).toBeNull();
	});

	it('reports nothing while no turn has reported', () => {
		expect(contextTokensOf([makeMessage('a1', MessageRole.ASSISTANT, 'hello')])).toBeNull();
	});
});

describe('compactionThreshold', () => {
	it('is the budget share of the window', () => {
		expect(compactionThreshold(100000, 80, 0)).toBe(80000);
	});

	it('comes earlier when the budget leaves no room for a whole response', () => {
		expect(compactionThreshold(100000, 80, 32000)).toBe(68000);
		expect(compactionThreshold(100000, 80, 8000)).toBe(80000);
	});

	it('ignores an output limit as large as the window', () => {
		expect(compactionThreshold(4096, 80, 4096)).toBe(3276);
	});

	it('is unknown without a window or a budget', () => {
		expect(compactionThreshold(null, 80, 0)).toBeNull();
		expect(compactionThreshold(0, 80, 0)).toBeNull();
		expect(compactionThreshold(4096, Number.NaN, 0)).toBeNull();
		// an emptied number field reads as 0: that is no budget, not a standing order to compact
		expect(compactionThreshold(4096, Number(''), 0)).toBeNull();
	});
});

describe('shouldAutoCompact', () => {
	it('compacts at the threshold or past it', () => {
		expect(shouldAutoCompact(80000, 80000)).toBe(true);
		expect(shouldAutoCompact(99000, 80000)).toBe(true);
	});

	it('leaves a conversation below it as it is', () => {
		expect(shouldAutoCompact(79999, 80000)).toBe(false);
	});

	it('decides nothing without a measurement or a threshold', () => {
		expect(shouldAutoCompact(null, 80000)).toBe(false);
		expect(shouldAutoCompact(99000, null)).toBe(false);
	});
});

describe('estimateTokens', () => {
	it('counts the text, reasoning and tool calls a message carries', () => {
		const chars = COMPACTION.CHARS_PER_TOKEN * 3;

		expect(
			estimateTokens([
				{ content: 'x'.repeat(chars), reasoningContent: 'y'.repeat(chars), toolCalls: '' }
			])
		).toBe(6);
	});

	it("counts the text of a message's attachments", () => {
		const chars = COMPACTION.CHARS_PER_TOKEN * 2;

		expect(
			estimateTokens([
				{
					content: '',
					extra: [
						{ content: 'x'.repeat(chars), name: 'a.txt', type: AttachmentType.TEXT },
						{ base64Url: 'data:', name: 'b.png', type: AttachmentType.IMAGE }
					]
				}
			])
		).toBe(2);
	});

	it('weights non-ASCII text denser than ASCII prose', () => {
		const cjk = '\u4e2d'.repeat(30);

		expect(estimateTokens([{ content: cjk }])).toBe(
			Math.ceil(cjk.length / COMPACTION.NON_ASCII_CHARS_PER_TOKEN)
		);
		expect(estimateTokens([{ content: 'abcd' + '\u4e2d'.repeat(3) }])).toBe(3);
	});
});

describe('keptSteps', () => {
	const step = (id: string, tokens: number) =>
		makeMessage(id, MessageRole.USER, 'x'.repeat(tokens * COMPACTION.CHARS_PER_TOKEN));

	it('keeps up to the step count without a token budget', () => {
		const view = [step('u1', 10), step('u2', 10), step('u3', 10)];

		expect(keptSteps(view, 2, null)).toBe(2);
	});

	it('keeps only the latest steps that fit the token budget together', () => {
		const view = [step('u1', 10), step('u2', 10), step('u3', 10)];

		expect(keptSteps(view, 10, 25)).toBe(2);
	});

	it('summarizes a latest step too large for the budget', () => {
		const view = [step('u1', 10), step('u2', 500)];

		expect(keptSteps(view, 10, 100)).toBe(0);
		expect(canCompactMessages(view, keptSteps(view, 10, 100))).toBe(true);
	});

	it('counts an assistant step with its tool results', () => {
		const view = [
			step('u1', 10),
			makeMessage('a1', MessageRole.ASSISTANT, 'x'.repeat(4)),
			makeMessage('t1', MessageRole.TOOL, 'x'.repeat(400 * COMPACTION.CHARS_PER_TOKEN))
		];

		expect(keptSteps(view, 10, 100)).toBe(0);
	});
});

describe('overflowKeptSteps', () => {
	const view = [
		makeMessage('u1', MessageRole.USER, 'a'),
		makeMessage('u2', MessageRole.USER, 'b'),
		makeMessage('u3', MessageRole.USER, 'c')
	];

	it('keeps at most the latest step once the context overflowed', () => {
		expect(overflowKeptSteps(view, 2)).toBe(COMPACTION.OVERFLOW_KEPT_STEPS);
		expect(canCompactMessages(view, overflowKeptSteps(view, 2))).toBe(true);
	});

	it('never keeps more than the sizes allowed', () => {
		expect(overflowKeptSteps(view, 0)).toBe(0);
	});

	it('keeps none when the branch has a single step, so a short run still compacts', () => {
		const single = [makeMessage('u1', MessageRole.USER, 'a')];

		expect(overflowKeptSteps(single, 2)).toBe(0);
		expect(canCompactMessages(single, overflowKeptSteps(single, 2))).toBe(true);
	});
});
