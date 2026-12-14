/**
 * The `tools` and `flow` extension points: tools the model can call that an
 * extension lists and runs, and hooks that run around every agentic flow.
 * Llama Chat's own tools, the browser's and llama-server's, come through the
 * same `tools` point as MCP's.
 */

import type { ServerToolType, ToolSource } from '#lib/enums/index.ts';
import type { OpenAIToolDefinition, ToolExecutionResult } from '#lib/types/index.ts';
import type { Component } from 'svelte';

export interface FlowInfo {
	conversationId: string;
}

/** Called when an agentic flow starts; a returned function runs when the flow ends. */
export type FlowHook = (flow: FlowInfo) => void | (() => void | Promise<void>);

export interface ToolProviderEntry {
	definition: OpenAIToolDefinition;
	/**
	 * The group the tool is listed under and switched off with, e.g. one MCP server's id. Not
	 * empty. Without one, the tool is listed under its provider's source.
	 */
	groupId?: string;
	groupLabel?: string;
}

export interface ToolProviderCall {
	/** The arguments as the model wrote them: a JSON string. */
	arguments: string;
	id: string;
	name: string;
}

/** What a provider's `execute` gets besides the call. */
export interface ToolProviderContext {
	conversationId: string;
	/** The model the flow runs with. */
	model: string;
	signal?: AbortSignal;
	/**
	 * Show the output so far of a tool that streams, each call replacing the last. Not given
	 * where the flow shows no output before the call ends.
	 */
	update?(content: string): void;
}

/** What the tools panel says about a provider while there is no tool to list. */
export interface ToolProviderEmptyHint {
	/** How to get the tools, read in front of `toolsLabel`: "Enable MCP Server(s) to access". */
	action: string;
	/** The same as one full sentence, for the plain-text hint. */
	sentence: string;
	/** What the provider's tools are called: "MCP Tools". */
	toolsLabel: string;
}

export interface ToolGroupIdentityProps {
	groupId: string;
	label: string;
}

/** A group a provider has set up but switched off. */
export interface ToolProviderOffGroup {
	groupId: string;
	label: string;
}

export interface ToolProvider {
	/** The tool category the provider's tools belong to. One provider per category. */
	source: ToolSource;
	/**
	 * How to get tools from the provider, shown while the tools panel is empty. Nothing when the provider's way to
	 * set it up is hidden, so the panel does not point at it.
	 */
	emptyHint?(): ToolProviderEmptyHint | undefined;
	/**
	 * Whether the provider is switched on. Off, it offers no tools and the app hides what sets
	 * it up. On when not given.
	 */
	enabled?(): boolean;
	/** The tools on offer right now. The tools store reads this reactively. */
	entries(): ToolProviderEntry[];
	/** What the provider's tools are called, e.g. "MCP Tools": named for a tool of no server. */
	label?: string;
	/** Run one tool call. Throws when the call fails. */
	execute(call: ToolProviderCall, context: ToolProviderContext): Promise<ToolExecutionResult>;
	/** Turn on a group listed by {@link offGroups}, so its tools come on offer. */
	enableGroup?(groupId: string): Promise<void>;
	/** Groups set up but switched off, so they offer no tools: listed with their switch off. */
	offGroups?(): ToolProviderOffGroup[];
	/** Icon URL of a group, when it has one. */
	groupIcon?(groupId: string): string | null;
	/** Draws a group's name in the tools settings, in place of the plain label. */
	groupIdentity?: Component<ToolGroupIdentityProps>;
	/** Whether the provider could offer tools under the current settings, connected or not. */
	isConfigured(): boolean;
	/**
	 * llama-server's tools of this `/tools` type are the provider's to list and
	 * run, in place of the core's server tools: the provider reads them with
	 * `toolsStore.serverToolsOfType()`. While the provider is off, the core
	 * lists them as server tools again.
	 */
	serverToolType?: ServerToolType;
	/** Get the tools ready to list and call, before a flow asks for them. */
	prepare?(): Promise<void>;
	/** Look for the tools again. Called when the tools panel opens. */
	refresh?(): void | Promise<void>;
	/** Icon URL for a call of this tool, also when the tool is not on offer any more. */
	toolIcon?(toolName: string): string | null;
}
