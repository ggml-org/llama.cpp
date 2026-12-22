<!-- A server that registers no apps by itself (GitHub, for one): the user registers an OAuth app
     with its provider and enters the app's client ID here, before signing in -->
<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { LogIn } from '@lucide/svelte';
	import { ActionIconCopyToClipboard } from '#lib/components/app/index.ts';
	import { mcpOAuthRedirectUrl } from '#lib/extensions/mcp/client.ts';
	import { MCP_GITHUB_HOSTS, MCP_OAUTH_CLIENT_NAME } from '#lib/extensions/mcp/constants/index.ts';
	import { mcpOAuthFlow, type McpOAuthServer } from '#lib/extensions/mcp/oauth/flow.svelte.ts';
	import { browser } from '$app/env';

	interface Props {
		/** The server the app is registered for, under the id it will be saved with. */
		server: McpOAuthServer;
		/** Starts the sign-in, once the client is saved. */
		onSignIn: () => void;
	}

	let { onSignIn, server }: Props = $props();

	const appOrigin = browser ? window.location.origin : '';

	let clientId = $state('');
	let clientSecret = $state('');
	let redirectUrl = $derived(mcpOAuthRedirectUrl());
	let issuerHost = $derived(mcpOAuthFlow.issuerHost(server));
	let isGitHub = $derived.by(() => {
		try {
			const host = new URL(server.url).hostname.toLowerCase();

			return MCP_GITHUB_HOSTS.some((known) => host === known || host.endsWith(`.${known}`));
		} catch {
			return false;
		}
	});

	function saveClientAndSignIn() {
		if (!clientId.trim()) return;

		mcpOAuthFlow.useClient(server, { clientId, clientSecret });
		clientSecret = '';
		onSignIn();
	}
</script>

{#snippet copyable(text: string, copyLabel: string)}
	<div
		class="flex items-center gap-1 rounded-md border border-border/60 bg-muted/40 py-1 pr-1 pl-3"
	>
		<code class="min-w-0 flex-1 truncate text-caption">{text}</code>

		<ActionIconCopyToClipboard ariaLabel={copyLabel} {text} />
	</div>
{/snippet}

<div class="grid w-full gap-3">
	<div class="grid gap-1.5 text-caption text-muted-foreground">
		<p>
			{issuerHost ?? 'This server'} does not register apps by itself. Register an OAuth app once, then
			enter its client ID here.
		</p>

		{#if isGitHub}
			<div class="grid gap-3 rounded-xl border border-border/60 bg-background p-4 text-foreground">
				<p class="text-label">Register a new OAuth app</p>

				<a
					class="w-fit text-caption text-primary underline underline-offset-2"
					href="https://github.com/settings/developers"
					rel="noopener noreferrer"
					target="_blank"
				>
					Open GitHub developer settings, then OAuth Apps, New OAuth App
				</a>

				<div class="grid gap-1">
					<span class="text-caption font-medium">Application name</span>

					<div class="rounded-md border border-border/60 bg-muted/40 px-3 py-1.5 text-body-sm">
						{MCP_OAUTH_CLIENT_NAME}
					</div>
				</div>

				<div class="grid gap-1">
					<span class="text-caption font-medium">Homepage URL</span>

					{@render copyable(appOrigin, 'Copy the homepage URL')}
				</div>

				<div class="grid gap-1">
					<span class="text-caption font-medium">Authorization callback URL</span>

					{@render copyable(redirectUrl, 'Copy the callback URL')}
				</div>

				<p class="text-caption text-muted-foreground">
					Keep Enable Device Flow off, then click Register application.
				</p>
			</div>

			<p class="text-caption">
				On the new app's page, copy its Client ID below, and its client secret if you generate one.
			</p>
		{:else}
			<ol class="flex list-decimal flex-col gap-1 pl-5">
				<li>Register a new OAuth app with the server's provider.</li>

				<li>Set its callback (redirect) URL to the redirect URL below.</li>
			</ol>
		{/if}

		<p>Want to skip OAuth? Paste a personal access token below instead.</p>
	</div>

	{#if !isGitHub}
		{@render copyable(redirectUrl, 'Copy the redirect URL')}
	{/if}

	<div class="grid gap-1">
		<Label class="text-caption" for="new-server-client-id">Client ID</Label>

		<!-- not `required`: the form around it also saves a server that takes a token instead -->
		<Input
			bind:value={clientId}
			autocomplete="off"
			id="new-server-client-id"
			onkeydown={(event) => {
				if (event.key !== 'Enter') return;

				event.preventDefault();
				saveClientAndSignIn();
			}}
		/>
	</div>

	<div class="grid gap-1">
		<Label class="text-caption" for="new-server-client-secret">Client secret (if it has one)</Label>

		<Input
			bind:value={clientSecret}
			autocomplete="off"
			id="new-server-client-secret"
			type="password"
		/>
	</div>

	<!-- a button, not a submit: the form around it adds the server -->
	<Button
		class="justify-self-start"
		disabled={!clientId.trim()}
		onclick={saveClientAndSignIn}
		size="sm"
		type="button"
	>
		<LogIn class="size-icon-md" />

		Save and sign in
	</Button>
</div>
