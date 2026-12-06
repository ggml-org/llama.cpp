<script lang="ts" module>
	import StateGallery from '../../helpers/StateGallery.svelte';
	import StateGalleryItem from '../../helpers/StateGalleryItem.svelte';
	import { Chip } from '@ggml-org/llama-ui/ui/chip';
	import { MessageSquareText, SquareTerminal } from '@lucide/svelte';
	import { defineMeta } from '@storybook/addon-svelte-csf';

	const { Story } = defineMeta({
		component: Chip,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama UI/Components/Actions/Chip'
	});
</script>

<Story asChild name="Default">
	<StateGallery columns={3}>
		<StateGalleryItem label="Icon and label">
			<Chip><SquareTerminal /><span class="truncate">1 background task</span></Chip>
		</StateGalleryItem>

		<StateGalleryItem label="Long label">
			<Chip class="max-w-48">
				<MessageSquareText /><span class="truncate">A custom system message that runs long</span>
			</Chip>
		</StateGalleryItem>

		<StateGalleryItem label="Disabled">
			<Chip disabled><MessageSquareText /><span class="truncate">Custom system message</span></Chip>
		</StateGalleryItem>
	</StateGallery>
</Story>
