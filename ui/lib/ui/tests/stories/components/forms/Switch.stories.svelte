<script lang="ts" module>
	import StateGallery from '../../helpers/StateGallery.svelte';
	import StateGalleryItem from '../../helpers/StateGalleryItem.svelte';
	import { Label } from '@ggml-org/llama-ui/ui/label';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { defineMeta } from '@storybook/addon-svelte-csf';

	const { Story } = defineMeta({
		component: Switch,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama UI/Components/Forms/Switch'
	});
</script>

<Story asChild name="Default">
	<StateGallery columns={4} minItemWidth="9rem">
		<StateGalleryItem label="Off">
			<Label class="flex items-center gap-2"><Switch /> Stream</Label>
		</StateGalleryItem>

		<StateGalleryItem label="On">
			<Label class="flex items-center gap-2"><Switch checked /> Stream</Label>
		</StateGalleryItem>

		<StateGalleryItem label="Disabled, off">
			<Label class="flex items-center gap-2"><Switch disabled /> Stream</Label>
		</StateGalleryItem>

		<StateGalleryItem label="Disabled, on">
			<Label class="flex items-center gap-2"><Switch checked disabled /> Stream</Label>
		</StateGalleryItem>
	</StateGallery>
</Story>

<Story asChild name="Sizes">
	<StateGallery columns={3} minItemWidth="9rem">
		<StateGalleryItem label="Small">
			<Label class="flex items-center gap-2"><Switch checked size="sm" /> Stream</Label>
		</StateGalleryItem>

		<StateGalleryItem label="Medium">
			<Label class="flex items-center gap-2"><Switch checked size="md" /> Stream</Label>
		</StateGalleryItem>

		<StateGalleryItem label="Large">
			<Label class="flex items-center gap-2"><Switch checked size="lg" /> Stream</Label>
		</StateGalleryItem>
	</StateGallery>
</Story>
