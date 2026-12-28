<script lang="ts">
	import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { KeyRound, Loader2, LogIn, ShieldCheck } from '@lucide/svelte';
	import { ActionIconCopyToClipboard } from '#lib/components/app/index.ts';
	import { HUGGING_FACE_ENABLED } from '#lib/constants/index.ts';
	import { mcpOAuthRedirectUrl } from '#lib/extensions/mcp/client.ts';
	import McpServerCardSignInRow from '#lib/extensions/mcp/components/McpServerCard/McpServerCardSignInRow.svelte';
	import { MCP_SIGN_IN_TEXT as TEXT } from '#lib/extensions/mcp/constants/index.ts';
	import { mcpOAuthFlow } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
	import { signOutOfServer } from '#lib/extensions/mcp/sign-in.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import { signOutOfHuggingFace } from '#lib/stores/index.ts';
	import type { MCPServerSettingsEntry } from '#lib/types/index.ts';

	interface Props {
		server: MCPServerSettingsEntry;
		/** The server is connected right now. */
		connected: boolean;
		/** Also offer a sign-in the server works without. */
		showOptional?: boolean;
	}

	let { connected, server, showOptional = false }: Props = $props();

	let target = $derived({ id: server.id, url: server.url, useProxy: server.useProxy });
	// the Hub's server may be signed in with the Hugging Face account, e.g. from sharing
	let usesAccount = $derived(connected && mcpStore.usesHuggingFaceAccount(server));
	let signedIn = $derived(usesAccount || mcpOAuthFlow.isSignedIn(target));
	let signingIn = $derived(mcpOAuthFlow.isSigningIn(server.id));
	let needsSignIn = $derived(mcpOAuthFlow.needsSignIn(server.id));
	let needsClientId = $derived(mcpOAuthFlow.needsClientId(server.id));
	let error = $derived(mcpOAuthFlow.errorFor(server.id));
	let issuerHost = $derived(
		usesAccount ? new URL(server.url).host : mcpOAuthFlow.issuerHost(target)
	);
	let offeredHost = $derived(mcpOAuthFlow.offeredSignIn(server.id));
	let redirectUrl = $derived(mcpOAuthRedirectUrl());

	let clientId = $state('');
	let clientSecret = $state('');
	let signingOut = $state(false);

	// a server that works without signing in may still offer it, e.g. for more of what it has
	$effect(() => {
		if (!showOptional || !connected || signedIn || needsSignIn) return;

		const config = mcpStore.buildServerConfig(server);

		if (config) void mcpOAuthFlow.checkSignInOffer(server.id, config);
	});

	function signIn() {
		mcpOAuthFlow.signInWithPopup(target);
	}

	function useClientAndSignIn(event: SubmitEvent) {
		event.preventDefault();

		if (!clientId.trim()) return;

		mcpOAuthFlow.useClient(target, { clientId, clientSecret });
		clientSecret = '';
		signIn();
	}

	async function signOut() {
		signingOut = true;

		try {
			// Hugging Face is signed out as a whole: for sharing, and for each of the Hub's servers
			if (HUGGING_FACE_ENABLED && isHuggingFaceMcpUrl(server.url)) await signOutOfHuggingFace();
			else await signOutOfServer(server);
		} finally {
			signingOut = false;
		}
	}
</script>

{#if signingIn}
	<McpServerCardSignInRow detail={TEXT.FINISH_DETAIL} title={TEXT.FINISH}>
		{#snippet leading()}
			<Loader2 class="size-icon-md animate-spin" />
		{/snippet}

		{#snippet action()}
			<Button onclick={() => mcpOAuthFlow.cancelSignIn(server.id)} size="sm" variant="ghost">
				{TEXT.CANCEL}
			</Button>
		{/snippet}
	</McpServerCardSignInRow>
{:else if needsClientId}
	<form
		class="grid gap-3 rounded-lg bg-background/60 p-3 dark:bg-background/40"
		onsubmit={useClientAndSignIn}
	>
		<p class="text-caption text-muted-foreground">
			{issuerHost ?? 'This server'} does not register apps by itself. Register an OAuth app there with
			this redirect URL, then enter its client ID.
		</p>

		<div class="flex items-center gap-1 rounded-md bg-muted/60 px-2 py-1">
			<code class="min-w-0 flex-1 truncate text-caption">{redirectUrl}</code>

			<ActionIconCopyToClipboard ariaLabel="Copy the redirect URL" text={redirectUrl} />
		</div>

		<div class="grid gap-1.5">
			<Label class="text-caption" for="mcp-client-id-{server.id}">Client ID</Label>

			<Input bind:value={clientId} autocomplete="off" id="mcp-client-id-{server.id}" required />
		</div>

		<div class="grid gap-1.5">
			<Label class="text-caption" for="mcp-client-secret-{server.id}"
				>Client secret (if it has one)</Label
			>

			<Input
				bind:value={clientSecret}
				autocomplete="off"
				id="mcp-client-secret-{server.id}"
				type="password"
			/>
		</div>

		<Button class="justify-self-start" disabled={!clientId.trim()} size="sm" type="submit">
			<KeyRound class="size-icon-md" />

			Save and sign in
		</Button>
	</form>
{:else if needsSignIn}
	<McpServerCardSignInRow
		detail={issuerHost ? TEXT.withHost(issuerHost) : TEXT.REQUIRED_DETAIL}
		title={TEXT.REQUIRED}
	>
		{#snippet leading()}
			<KeyRound class="size-icon-md" />
		{/snippet}

		{#snippet action()}
			<Button onclick={signIn} size="sm">
				<LogIn class="size-icon-md" />

				{TEXT.SIGN_IN}
			</Button>
		{/snippet}
	</McpServerCardSignInRow>
{:else if showOptional && offeredHost && connected && !signedIn}
	<McpServerCardSignInRow detail={TEXT.withHost(offeredHost)} title={TEXT.OPTIONAL}>
		{#snippet leading()}
			<KeyRound class="size-icon-md" />
		{/snippet}

		{#snippet action()}
			<Button onclick={signIn} size="sm" variant="outline">
				<LogIn class="size-icon-md" />

				{TEXT.SIGN_IN}
			</Button>
		{/snippet}
	</McpServerCardSignInRow>
{:else if signedIn && connected}
	<McpServerCardSignInRow
		detail={issuerHost ? TEXT.withHost(issuerHost) : undefined}
		title={TEXT.SIGNED_IN}
	>
		{#snippet leading()}
			<ShieldCheck class="size-icon-md" />
		{/snippet}

		{#snippet action()}
			<Button disabled={signingOut} onclick={signOut} size="sm" variant="ghost">
				{TEXT.SIGN_OUT}
			</Button>
		{/snippet}
	</McpServerCardSignInRow>
{/if}

{#if error && !signingIn}
	<p class="text-caption text-destructive">{error}</p>
{/if}
