/**
 * How MCP prompts and resources are drawn in the chat: a message that is only
 * an MCP prompt, and the MCP items of an attachments list.
 */

import { AttachmentType, MessageRole } from '#lib/enums/index.ts';
import McpPromptAttachmentRenderer from '#lib/extensions/mcp/components/contributions/McpPromptAttachmentRenderer.svelte';
import McpPromptMessageRenderer from '#lib/extensions/mcp/components/contributions/McpPromptMessageRenderer.svelte';
import McpResourceAttachmentRenderer from '#lib/extensions/mcp/components/contributions/McpResourceAttachmentRenderer.svelte';
import type { ExtensionContext } from '#lib/extensions/types.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import { isMcpPrompt, isMcpResource } from '#lib/utils/index.ts';

/** A user message with no text and exactly one extra, an MCP prompt. */
function isMcpPromptMessage(message: DatabaseMessage): boolean {
	if (message.role !== MessageRole.USER) return false;

	if (message.content.trim()) return false;

	if (!message.extra || message.extra.length !== 1) return false;

	return message.extra[0].type === AttachmentType.MCP_PROMPT;
}

/** Contribute MCP's message and attachment renderers. */
export function contributeRenderers(ctx: ExtensionContext): void {
	ctx.contribute('messageRenderers', {
		component: McpPromptMessageRenderer,
		forkable: false,
		match: isMcpPromptMessage
	});

	ctx.contribute('attachmentRenderers', {
		component: McpPromptAttachmentRenderer,
		match: isMcpPrompt
	});

	// the resource renderer opens its own preview dialog
	ctx.contribute('attachmentRenderers', {
		component: McpResourceAttachmentRenderer,
		match: isMcpResource
	});
}
