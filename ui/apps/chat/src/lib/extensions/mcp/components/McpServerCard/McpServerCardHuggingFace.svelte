<script lang="ts">
	import { bearerTokenOf } from '#lib/extensions/mcp/bearer-token.ts';
	import { MCP_SIGN_IN_TEXT as TEXT } from '#lib/extensions/mcp/constants/index.ts';
	import { huggingFaceAccountCanSignIn } from '#lib/extensions/mcp/hf-account.ts';
	import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
	import McpServerCardSignInRow from '#lib/extensions/mcp/components/McpServerCard/McpServerCardSignInRow.svelte';
	import { isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
	import { HfLogo } from '@ggml-org/llama-huggingface/svelte';
	import { ModelOrgAvatar } from '@ggml-org/llama-ui/models';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Loader2, LogIn, ShieldCheck } from '@lucide/svelte';
	import { HUGGING_FACE_ENABLED } from '#lib/constants/index.ts';
	import { huggingFace } from '#lib/stores/index.ts';
	import type { MCPServerSettingsEntry } from '#lib/types/index.ts';

	interface Props {
		server: MCPServerSettingsEntry;
	}

	let { server }: Props = $props();

	/** The sign-in pops up in its own window, named so a second click reuses it. */
	const POPUP_NAME = 'llama-huggingface-sign-in';
	const POPUP_FEATURES = 'popup,width=520,height=720';

	// the Hub's MCP server is signed in with the Hugging Face account, once that account is set up
	// a server given its own bearer token uses that, not the account: the token row says so
	let applies = $derived(
		HUGGING_FACE_ENABLED && isHuggingFaceMcpUrl(server.url) && !bearerTokenOf(server.headers)
	);
	let account = $derived(huggingFace.user);
	// the token's scopes are not reactive: read them again each time a sign-in ends
	let canAct = $derived.by(() => {
		void huggingFace.isSigningInWithHf;

		return applies && huggingFaceAccountCanSignIn();
	});
	let isSigningIn = $derived(huggingFace.isSigningInWithHf);
	let isSignedInNeedsAccess = $derived(applies && account !== null && !canAct && !isSigningIn);
	let signingOut = $state(false);

	// a sign-in started here reconnects the server, so it picks up the account's token
	let reconnectWhenSignedIn = $state(false);

	$effect(() => {
		if (reconnectWhenSignedIn && canAct && !isSigningIn) {
			reconnectWhenSignedIn = false;
			void reconnect();
		}
	});

	function signIn() {
		// the popup opens in the click itself: a browser blocks one opened after an await
		const popup = window.open('', POPUP_NAME, POPUP_FEATURES);

		reconnectWhenSignedIn = true;
		void huggingFace.signInWithHuggingFace(popup);
	}

	function cancelSignIn() {
		reconnectWhenSignedIn = false;
		huggingFace.cancelSignInWithHf();
	}

	async function signOut() {
		signingOut = true;

		try {
			huggingFace.signOut();
			await reconnect();
		} finally {
			signingOut = false;
		}
	}

	/** Connects again, with the account's token if there is one, without it otherwise. */
	async function reconnect() {
		await mcpStore.disconnectServer(server.id);
		mcpStore.clearHealthCheck(server.id);
		await mcpStore.runHealthCheck(server, true);
	}
</script>

{#if applies}
	<div class="flex flex-col gap-2">
		{#if isSigningIn}
			<McpServerCardSignInRow detail={TEXT.FINISH_DETAIL} title={TEXT.FINISH}>
				{#snippet leading()}
					<Loader2 class="size-icon-md animate-spin" />
				{/snippet}

				{#snippet action()}
					<Button onclick={cancelSignIn} size="sm" variant="ghost">{TEXT.CANCEL}</Button>
				{/snippet}
			</McpServerCardSignInRow>
		{:else if canAct}
			<McpServerCardSignInRow
				detail={TEXT.HF_SIGNED_IN_DETAIL}
				title={account ? TEXT.signedInAs(account.name) : TEXT.SIGNED_IN}
			>
				{#snippet leading()}
					{#if account}
						<ModelOrgAvatar org={account.name} size="size-8" />
					{:else}
						<ShieldCheck class="size-icon-md" />
					{/if}
				{/snippet}

				{#snippet action()}
					<Button disabled={signingOut} onclick={signOut} size="sm" variant="ghost">
						{TEXT.SIGN_OUT}
					</Button>
				{/snippet}
			</McpServerCardSignInRow>
		{:else}
			<McpServerCardSignInRow
				detail={isSignedInNeedsAccess ? TEXT.SIGN_IN_AGAIN_DETAIL : TEXT.HF_DETAIL}
				title={isSignedInNeedsAccess ? TEXT.SIGN_IN_AGAIN : TEXT.HF_TITLE}
			>
				{#snippet leading()}
					<HfLogo class="size-icon-lg" />
				{/snippet}

				{#snippet action()}
					<Button onclick={signIn} size="sm" variant="outline">
						<LogIn class="size-icon-md" />

						{TEXT.SIGN_IN}
					</Button>
				{/snippet}
			</McpServerCardSignInRow>
		{/if}

		{#if huggingFace.oauthError && !isSigningIn}
			<p class="text-caption text-destructive">{huggingFace.oauthError}</p>
		{/if}
	</div>
{/if}
