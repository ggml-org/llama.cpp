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
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import type { MCPServerSettingsEntry } from '#lib/types/index.ts';

	interface Props {
		server: MCPServerSettingsEntry;
		/** The server is connected right now. */
		connected: boolean;
	}

	let { connected, server }: Props = $props();

	const POPUP_NAME = 'llama-mcp-sign-in';
	const POPUP_FEATURES = 'popup,width=520,height=720';

	let target = $derived({ id: server.id, url: server.url, useProxy: server.useProxy });
	let signedIn = $derived(mcpOAuthFlow.isSignedIn(target));
	let signingIn = $derived(mcpOAuthFlow.isSigningIn(server.id));
	let needsSignIn = $derived(mcpOAuthFlow.needsSignIn(server.id));
	let needsClientId = $derived(mcpOAuthFlow.needsClientId(server.id));
	let error = $derived(mcpOAuthFlow.errorFor(server.id));
	let issuerHost = $derived(mcpOAuthFlow.issuerHost(target));
	let offeredHost = $derived(mcpOAuthFlow.offeredSignIn(server.id));
	let isHubWithAccount = $derived(HUGGING_FACE_ENABLED && isHuggingFaceMcpUrl(server.url));
	let redirectUrl = $derived(mcpOAuthRedirectUrl());

	let clientId = $state('');
	let clientSecret = $state('');
	let signingOut = $state(false);

	// a server that works without signing in may still offer it, e.g. for more of what it has
	$effect(() => {
		// the Hub's MCP server signs in with the Hugging Face account instead, on its own row
		if (!connected || signedIn || needsSignIn || isHubWithAccount) return;

		const config = mcpStore.buildServerConfig(server);

		if (config) void mcpOAuthFlow.checkSignInOffer(server.id, config);
	});

	function signIn() {
		// the popup opens in the click itself: a browser blocks one opened after an await
		const popup = window.open('', POPUP_NAME, POPUP_FEATURES);

		void mcpOAuthFlow.signIn(target, popup);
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
			await mcpOAuthFlow.signOut(target);
			// its tools go with the tokens; the check that follows shows the sign-in again
			await mcpStore.disconnectServer(server.id);
			mcpStore.clearHealthCheck(server.id);
			await mcpStore.runHealthCheck(server, true);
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
{:else if offeredHost && connected && !signedIn}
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
