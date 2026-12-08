<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { KeyRound, ShieldCheck, ShieldX } from '@lucide/svelte';
	import { bearerTokenOf } from '#lib/extensions/mcp/bearer-token.ts';
	import McpServerCardSignInRow from '#lib/extensions/mcp/components/McpServerCard/McpServerCardSignInRow.svelte';
	import {
		MCP_AUTH_REJECTED_PATTERN,
		MCP_TOKEN_TEXT as TEXT,
		MCP_TOKEN_VISIBLE_CHARS
	} from '#lib/extensions/mcp/constants/index.ts';
	import type { MCPServerSettingsEntry } from '#lib/types/index.ts';

	interface Props {
		server: MCPServerSettingsEntry;
		/** The server is connected right now. */
		connected: boolean;
		/** The error the last connection ended with, if any. */
		errorMessage?: string;
		/** Opens the server's edit form, where the token is set. */
		onEdit: () => void;
	}

	let { connected, errorMessage, onEdit, server }: Props = $props();

	let token = $derived(bearerTokenOf(server.headers));

	let isRejected = $derived(!!errorMessage && MCP_AUTH_REJECTED_PATTERN.test(errorMessage));
</script>

<!-- a bearer token's state, in the same row as an OAuth sign-in: in use, refused, or needed -->
{#if token && isRejected}
	<McpServerCardSignInRow detail={TEXT.NOT_ACCEPTED_DETAIL} title={TEXT.NOT_ACCEPTED}>
		{#snippet leading()}
			<ShieldX class="size-icon-md text-fg-danger" />
		{/snippet}

		{#snippet action()}
			<Button onclick={onEdit} size="sm">{TEXT.UPDATE}</Button>
		{/snippet}
	</McpServerCardSignInRow>
{:else if token && connected}
	<McpServerCardSignInRow
		detail={TEXT.endingIn(token.slice(-MCP_TOKEN_VISIBLE_CHARS))}
		title={TEXT.SIGNED_IN}
	>
		{#snippet leading()}
			<ShieldCheck class="size-icon-md" />
		{/snippet}

		{#snippet action()}
			<Button onclick={onEdit} size="sm" variant="ghost">{TEXT.CHANGE}</Button>
		{/snippet}
	</McpServerCardSignInRow>
{:else if !token && isRejected}
	<McpServerCardSignInRow detail={TEXT.REQUIRED_DETAIL} title={TEXT.REQUIRED}>
		{#snippet leading()}
			<KeyRound class="size-icon-md" />
		{/snippet}

		{#snippet action()}
			<Button onclick={onEdit} size="sm">{TEXT.ADD}</Button>
		{/snippet}
	</McpServerCardSignInRow>
{/if}
