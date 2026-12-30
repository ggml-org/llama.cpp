<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ServerErrorSplash from '#lib/components/app/servers/ServerErrorSplash.svelte';

	// the screen shown when the app can't reach its server
	const { Story } = defineMeta({
		parameters: {
			layout: 'centered'
		},
		title: 'Llama Chat/Servers/ServerSplash'
	});
</script>

<Story asChild name="Default">
	<ServerErrorSplash
		class="h-96"
		error="Failed to fetch: the server at localhost:9931 is not reachable"
		onRetry={() => console.log('retry')}
	/>
</Story>
