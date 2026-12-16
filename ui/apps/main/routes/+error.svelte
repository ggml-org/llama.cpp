<script lang="ts">
	import { page } from '$app/state';
	import { ChatError } from '$main/hooks.client';
</script>

{#if ChatError}
	<ChatError />
{:else}
	<p>{page.error?.message}</p>
{/if}
