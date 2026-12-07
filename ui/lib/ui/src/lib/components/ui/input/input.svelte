<script lang="ts">
	import { cn, type WithElementRef } from '../utils';
	import type { HTMLInputAttributes, HTMLInputTypeAttribute } from 'svelte/elements';

	type InputType = Exclude<HTMLInputTypeAttribute, 'file'>;

	type Props = WithElementRef<
		Omit<HTMLInputAttributes, 'type'> &
			({ type: 'file'; files?: FileList } | { type?: InputType; files?: undefined }) & {
			/** The frosted look behind a translucent field; off where the field carries its own controls. */
			frosted?: boolean;
		}
>;

	let {
		class: className,
		files = $bindable(),
		/** The frosted look: blurs what sits behind a translucent field. Off where the field
		    carries controls of its own, as the search's icon does. */
		frosted = true,
		ref = $bindable(null),
		type,
		value = $bindable(),
		...restProps
	}: Props = $props();
</script>

{#if type === 'file'}
	<input
		bind:files
		bind:this={ref}
		bind:value
		class={cn(
			'flex h-control-md w-full min-w-0 rounded-md border border-(--line-field) bg-transparent px-3 pt-1.5 text-label font-medium matte-well ring-offset-background transition-[color,box-shadow] outline-none selection:bg-primary selection:text-primary-foreground placeholder:text-(--fg-muted) disabled:cursor-not-allowed disabled:opacity-50 dark:bg-(--field-background)',
			'focus-visible:border-(--line-focus) focus-visible:ring-3 focus-visible:ring-ring/50',
			'aria-invalid:border-(--line-danger) aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40',
			className
		)}
		data-slot="input"
		type="file"
		{...restProps}
	/>
{:else}
	<input
		bind:this={ref}
		bind:value
		class={cn(
			'flex h-control-md w-full min-w-0 rounded-md border border-(--line-field) bg-(--field-background) px-3 py-1 text-body matte-well ring-offset-background transition-[color,box-shadow] outline-none selection:bg-primary selection:text-primary-foreground placeholder:text-(--fg-muted) disabled:cursor-not-allowed disabled:opacity-50 md:text-body-sm',
			'focus-visible:border-(--line-focus) focus-visible:ring-3 focus-visible:ring-ring/50',
			'aria-invalid:border-(--line-danger) aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40',
			className
		)}
		data-slot="input"
		style={frosted ? 'backdrop-filter: blur(0.5rem);' : undefined}
		{type}
		{...restProps}
	/>
{/if}
