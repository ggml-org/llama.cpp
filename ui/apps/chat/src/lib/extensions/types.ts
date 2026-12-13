/**
 * The extension contract: what an extension is, and the points of the app it
 * can add to. Built-in features and, later, installed plugins go through the
 * same contract.
 */

import type { SettingsAction } from '#lib/extensions/index.ts';
import type {
	ComposerAttachments,
	ComposerCommand,
	ComposerPicker
} from '#lib/extensions/points/composer.ts';
import type { AttachmentRenderer, MessageRenderer } from '#lib/extensions/points/renderers.ts';
import type { FlowHook, ToolProvider } from '#lib/extensions/points/tools.ts';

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

/** Stops what an extension started when it activated. */
export type ExtensionDispose = () => void;

/**
 * An extension's code: one function that adds its contributions, and returns
 * how to stop anything it started besides them.
 */
export interface Extension {
	activate(ctx: ExtensionContext): void | ExtensionDispose | Promise<void | ExtensionDispose>;
}

/** Handed to `activate`. */
export interface ExtensionContext {
	/** Add a contribution to an extension point. */
	contribute<P extends ExtensionPoint>(point: P, contribution: ExtensionPoints[P]): void;
}

/** Every extension point, with the shape of what goes into it. */
export interface ExtensionPoints {
	/** Attachments held outside the chat form's files until the message is sent. */
	composerAttachments: ComposerAttachments;
	/** Slash commands in the chat form's `/` picker. */
	composerCommands: ComposerCommand;
	/** Popover pickers the chat form mounts, opened by a command. */
	composerPickers: ComposerPicker;
	/** Runs around every agentic flow. */
	flow: FlowHook;
	/** Draws the attachments it claims, in place of the default attachment chip. */
	attachmentRenderers: AttachmentRenderer;
	/** Draws the messages it claims, in place of the default message. */
	messageRenderers: MessageRenderer;
	/** What the extension manages from Settings, as pages of the MCP section. */
	settingsActions: SettingsAction;
	/** Tools the model can call, listed and run by the extension. */
	tools: ToolProvider;
}

export type ExtensionPoint = keyof ExtensionPoints;
