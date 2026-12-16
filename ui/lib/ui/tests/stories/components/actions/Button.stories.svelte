<script lang="ts" module>
	import StateGallery from '../../helpers/StateGallery.svelte';
	import StateGalleryItem from '../../helpers/StateGalleryItem.svelte';
	import type { ButtonSize, ButtonVariant } from '@ggml-org/llama-ui/ui/button';
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import { Plus, Trash2 } from '@lucide/svelte';
	import { defineMeta } from '@storybook/addon-svelte-csf';

	const { Story } = defineMeta({
		component: Button,
		parameters: {
			layout: 'centered'
		},
		title: 'Llama UI/Components/Actions/Button'
	});

	const variants: NonNullable<ButtonVariant>[] = [
		'default',
		'secondary',
		'tertiary',
		'outline',
		'ghost',
		'destructive',
		'danger-secondary',
		'danger-ghost'
	];
	const sizes: NonNullable<ButtonSize>[] = ['xs', 'sm', 'default', 'lg'];
</script>

<Story asChild name="Default">
	<StateGallery columns={4}>
		{#each variants as variant (variant)}
			<StateGalleryItem label={variant}>
				<div class="flex flex-wrap items-center gap-2">
					{#each sizes as size (size)}
						<Button {size} {variant}>Button</Button>
					{/each}

					<Button aria-label="Add" size="icon" {variant}>
						<Plus />
					</Button>

					<Button disabled {variant}>Disabled</Button>
				</div>
			</StateGalleryItem>
		{/each}

		<StateGalleryItem label="With icon">
			<div class="flex flex-wrap items-center gap-2">
				<Button><Plus /> New chat</Button>

				<Button variant="destructive"><Trash2 /> Delete</Button>

				<Button variant="danger-secondary"><Trash2 /> Remove</Button>
			</div>
		</StateGalleryItem>
	</StateGallery>
</Story>
