/**
 * The extension contract: what an extension is, and the points of the app it
 * can add to. Built-in features and, later, installed plugins go through the
 * same contract.
 */

import type { ToolSource } from '#lib/enums/index.ts';
import type { OpenAIToolDefinition, ToolExecutionResult } from '#lib/types/index.ts';

/** An extension the app is composed with, before its code is loaded. */
export interface ExtensionManifest {
	/** Stable identity. */
	id: string;
	/**
	 * Imports the extension's code: a dynamic import, so the core never imports an
	 * extension's own code.
	 */
	load: () => Promise<{ default: Extension }>;
}

/** An extension's code: one function that adds its contributions. */
export interface Extension {
	activate(ctx: ExtensionContext): void | Promise<void>;
}

/** Handed to `activate`. */
export interface ExtensionContext {
	/** Add a contribution to an extension point. */
	contribute<P extends ExtensionPoint>(point: P, contribution: ExtensionPoints[P]): void;
}

/** Every extension point, with the shape of what goes into it. */
export interface ExtensionPoints {
	/** Runs around every agentic flow. */
	flow: FlowHook;
	/** Tools the model can call, listed and run by the extension. */
	tools: ToolProvider;
}

export type ExtensionPoint = keyof ExtensionPoints;

export interface FlowInfo {
	conversationId: string;
}

/** Called when an agentic flow starts; a returned function runs when the flow ends. */
export type FlowHook = (flow: FlowInfo) => void | (() => void | Promise<void>);

export interface ToolProviderEntry {
	definition: OpenAIToolDefinition;
	/** The group the tool is listed under and switched off with, e.g. one MCP server's id. */
	groupId: string;
	groupLabel: string;
}

export interface ToolProviderCall {
	/** The arguments as the model wrote them: a JSON string. */
	arguments: string;
	id?: string;
	name: string;
}

export interface ToolProvider {
	/** The tool category the provider's tools belong to. One provider per category. */
	source: ToolSource;
	/** The tools on offer right now. The tools store reads this reactively. */
	entries(): ToolProviderEntry[];
	/** Run one tool call. Throws when the call fails. */
	execute(call: ToolProviderCall, signal?: AbortSignal): Promise<ToolExecutionResult>;
	/** Icon URL of a group, when it has one. */
	groupIcon?(groupId: string): string | null;
	/** Whether the provider could offer tools under the current settings, connected or not. */
	isConfigured(): boolean;
	/** Get the tools ready to list and call, before a flow asks for them. */
	prepare?(): Promise<void>;
}
