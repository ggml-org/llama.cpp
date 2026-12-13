<script lang="ts" module>
	import { cn, type WithElementRef } from '../utils';
	import { tv } from '../utils';
	import type { HTMLAnchorAttributes, HTMLButtonAttributes } from 'svelte/elements';
	import type { VariantProps } from 'tailwind-variants';

	export const buttonVariants = tv({
		base: "focus-visible:border-ring focus-visible:ring-ring/50 aria-invalid:ring-destructive/20 dark:aria-invalid:ring-destructive/40 aria-invalid:border-destructive inline-flex shrink-0 items-center justify-center gap-2 whitespace-nowrap rounded-md text-label font-medium outline-none transition-all focus-visible:ring-3 disabled:pointer-events-none disabled:opacity-50 aria-disabled:pointer-events-none aria-disabled:opacity-50 [&_svg:not([class*='size-'])]:size-icon-md [&_svg]:pointer-events-none [&_svg]:shrink-0",
		defaultVariants: {
			size: 'default',
			variant: 'default'
		},
		variants: {
			size: {
				default: 'h-control-md px-4 py-2 has-[>svg]:px-3',
				icon: 'size-(--height-control-md)',
				'icon-lg': 'size-(--height-control-lg)',
				'icon-sm': 'size-5 rounded-sm',
				lg: 'h-control-lg rounded-lg px-6 has-[>svg]:px-4',
				sm: 'h-control-sm gap-1.5 rounded-md px-3 has-[>svg]:px-2.5',
				// a compact action inside a row or a block: caption text, no fixed height
				xs: 'gap-1.5 rounded-md px-2 py-1 text-caption [&_svg:not([class*=size-])]:size-icon-xs'
			},
			variant: {
				default:
					'matte-key-solid [--key-edge:var(--button-primary-edge)] bg-(--action-primary) text-(--fg-on-action) hover:bg-(--action-primary-hover)',
				destructive:
					'matte-key-solid [--key-edge:var(--button-danger-edge)] [--key-sheen-solid:var(--button-danger-sheen)] bg-(--action-danger) hover:bg-(--action-danger-hover) focus-visible:ring-destructive/20 dark:focus-visible:ring-destructive/40 text-(--fg-on-danger)!',
				// a danger action that stays quiet until pointed at: no fill of its own
				'danger-ghost':
					'text-(--fg-danger) hover:bg-(--action-danger-secondary) focus-visible:bg-(--action-danger-secondary) focus-visible:ring-destructive/20 dark:focus-visible:ring-destructive/40',
				'danger-secondary':
					'bg-(--action-danger-secondary) text-(--fg-danger) hover:bg-(--action-danger-secondary-hover) focus-visible:bg-(--action-danger-secondary-hover) focus-visible:ring-destructive/20 dark:focus-visible:ring-destructive/40',
				ghost:
					'hover:text-(--fg-default) hover:bg-(--action-ghost-hover) hover:shadow-(--button-shadow) hover:backdrop-blur-sm focus-visible:backdrop-blur-sm active:backdrop-blur-sm aria-expanded:backdrop-blur-sm',
				outline:
					'matte-key bg-(--field-background) hover:text-(--fg-default) hover:bg-(--action-ghost-hover) border border-(--line-control)',
				secondary:
					'matte-key bg-(--button-secondary-background) border border-(--button-secondary-border) text-(--fg-default) hover:bg-(--button-secondary-background-hover)',
				tertiary:
					'matte-key bg-(--button-tertiary-background) border border-(--button-tertiary-border) text-(--fg-default) hover:bg-(--button-tertiary-background-hover)'
			}
		}
	});

	export type ButtonVariant = VariantProps<typeof buttonVariants>['variant'];
	export type ButtonSize = VariantProps<typeof buttonVariants>['size'];

	export type ButtonProps = WithElementRef<HTMLButtonAttributes> &
		WithElementRef<HTMLAnchorAttributes> & {
			variant?: ButtonVariant;
			size?: ButtonSize;
		};
</script>

<script lang="ts">
	let {
		children,
		class: className,
		disabled,
		href = undefined,
		ref = $bindable(null),
		size = 'default',
		type = 'button',
		variant = 'default',
		...restProps
	}: ButtonProps = $props();
</script>

{#if href}
	<a
		bind:this={ref}
		aria-disabled={disabled}
		class={cn(buttonVariants({ size, variant }), className)}
		data-slot="button"
		data-variant={variant}
		href={disabled ? undefined : href}
		role={disabled ? 'link' : undefined}
		tabindex={disabled ? -1 : undefined}
		{...restProps}
	>
		{@render children?.()}
	</a>
{:else}
	<button
		bind:this={ref}
		class={cn(buttonVariants({ size, variant }), className)}
		data-slot="button"
		data-variant={variant}
		{disabled}
		{type}
		{...restProps}
	>
		{@render children?.()}
	</button>
{/if}

<style>
	a,
	button {
		cursor: pointer;
	}
</style>
