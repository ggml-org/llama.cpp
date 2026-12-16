<script>
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Input } from '@ggml-org/llama-ui/ui/input';

	let name = $state('');
	let greeting = $state('World');
</script>

<main class="grid min-h-dvh place-items-center px-6">
	<section class="w-full max-w-sm space-y-6">
		<h1 class="text-display break-words" aria-live="polite">Hello, {greeting}!</h1>
		<form class="flex gap-2" onsubmit={(event) => {
			event.preventDefault();
			greeting = name.trim() || 'World';
		}}>
			<Input aria-label="Your name" placeholder="Your name" bind:value={name} />
			<Button type="submit">Say hello</Button>
		</form>
		<Button href="./agent" data-sveltekit-reload variant="secondary">Open Agent</Button>
	</section>
</main>
