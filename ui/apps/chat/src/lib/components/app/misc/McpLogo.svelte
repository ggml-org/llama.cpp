<script lang="ts">
	import logo from '@ggml-org/llama-mcp/logo.svg?raw';

	interface Props {
		class?: string;
	}

	let { class: className = '' }: Props = $props();

	// the class goes on the svg itself, as on an icon component
	let svg = $derived(className ? logo.replace('<svg', `<svg class="${className}"`) : logo);
</script>

{@html svg}
