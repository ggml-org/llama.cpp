<script lang="ts">
	import { Chat } from '$main/hooks.client';

	let { children } = $props();
</script>

{#if Chat}
	<Chat>{@render children()}</Chat>
{:else}
	{@render children()}
{/if}

<style>
	:global(html.dark) {
		background-color: #111;
	}
</style>
