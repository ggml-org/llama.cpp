<script lang="ts">
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { agentPairing } from '#lib/stores/agent-pairing.svelte.ts';
	import { onDestroy } from 'svelte';
	import { toast } from 'svelte-sonner';

	let code = $state('');
	let link = $state('');
	let qr = $state('');
	let busy = $state(false);
	let expiry: ReturnType<typeof setTimeout>;
	onDestroy(() => clearTimeout(expiry));

	async function generate() {
		busy = true;
		try {
			const { default: qrcode } = await import('qrcode-generator');

			code = await agentPairing.issue();
			link = `${location.origin}${location.pathname}#agent-pair=${code}`;
			clearTimeout(expiry);
			expiry = setTimeout(() => {
				code = link = qr = '';
			}, 300000);
			const image = qrcode(0, 'M');

			image.addData(link);
			image.make();
			qr = image.createDataURL(5);
		} catch (error) {
			toast.error(String(error));
		} finally {
			busy = false;
		}
	}
</script>

<section class="flex flex-col items-start gap-3">
	<h3 class="font-medium">Agent access</h3>

	<Button disabled={busy} onclick={generate} variant="outline">Pair another device</Button>

	{#if code}
		<p>Scan on the other device or paste this code into Llama Chat. It works once for 5 minutes.</p>

		{#if qr}<img alt="Agent pairing QR code" src={qr} />{/if}

		<code class="break-all select-all">{code}</code>

		<Button
			onclick={() =>
				navigator.clipboard
					.writeText(link)
					.then(() => toast.success('Link copied'))
					.catch(() => toast.error('Could not copy link'))}
			variant="outline">Copy pairing link</Button
		>
	{/if}
</section>
