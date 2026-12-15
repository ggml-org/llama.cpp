<script lang="ts">
	import * as AlertDialog from '@ggml-org/llama-ui/ui/alert-dialog';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { agentMode } from '#lib/stores/agent-mode.svelte.ts';
	import { agentPairing } from '#lib/stores/agent-pairing.svelte.ts';
	import { conversationsStore } from '#lib/stores/index.ts';
	import { serverSessions } from '#lib/stores/server-sessions.svelte.ts';

	let code = $state('');
	let busy = $state(false);

	async function pair(event: SubmitEvent) {
		event.preventDefault();

		if (!code.trim() || busy) return;

		busy = true;
		try {
			if (await agentPairing.redeem(code)) {
				code = '';
				await serverSessions.client.connect();

				if (agentPairing.required)
					agentPairing.error = 'Allow cookies for this server to finish pairing.';
			}
		} finally {
			busy = false;
		}
	}
</script>

<AlertDialog.Root open={agentMode.server && agentPairing.required}>
	<AlertDialog.Content>
		<AlertDialog.Header>
			<AlertDialog.Title>Pair with llama-server</AlertDialog.Title>

			<AlertDialog.Description>
				{#if agentPairing.restarted}The server restarted. Pair again to continue.
				{/if}

				{#if agentPairing.paired}
					On a paired browser, open Settings > General > Pair another device to get a code or QR
					code. If you no longer have access to a paired browser, restart llama-server for a new
					pairing link.
				{:else}
					Open the pairing link printed in the llama-server terminal or paste its code below.
				{/if}
			</AlertDialog.Description>
		</AlertDialog.Header>

		<form class="flex flex-col gap-3" onsubmit={pair}>
			<Input
				bind:value={code}
				aria-label="Pairing code"
				autocomplete="off"
				placeholder="Pairing code or link"
			/>

			{#if agentPairing.error}
				<p class="text-destructive" role="alert">{agentPairing.error}</p>
			{/if}

			<AlertDialog.Footer>
				<Button
					onclick={() => void conversationsStore.selectMode(false)}
					type="button"
					variant="outline">Continue in browser mode</Button
				>

				<Button disabled={busy || !code.trim()} type="submit">Pair</Button>
			</AlertDialog.Footer>
		</form>
	</AlertDialog.Content>
</AlertDialog.Root>
