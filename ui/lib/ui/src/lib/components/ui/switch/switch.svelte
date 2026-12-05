<script lang="ts">
	import { cn, type WithoutChildrenOrChild } from '../utils.js';
	import { Switch as SwitchPrimitive } from 'bits-ui';

	/** How far the pointer travels before a press counts as a drag, not a click. */
	const DRAG_THRESHOLD_PX = 3;
	const PERCENT = 100;
	/** How long the click a browser sends after a drag is waited for, and swallowed. */
	const CLICK_AFTER_DRAG_MS = 100;

	let {
		checked = $bindable(false),
		class: className,
		disabled,
		ref = $bindable(null),
		size = 'sm',
		...restProps
	}: WithoutChildrenOrChild<SwitchPrimitive.RootProps> & {
		/** `sm` sits in dense rows and menus, `md` in a settings row, `lg` is sized for a finger. */
		size?: 'sm' | 'md' | 'lg';
	} = $props();

	let thumbRef = $state<HTMLElement | null>(null);

	// The thumb is a pill inset in its track, wider than tall, so it reads as something to slide.
	// The thumb can be dragged, by mouse or by finger: it follows the pointer along the track and
	// the switch takes the side it is let go on. A press that does not move stays a click.
	let drag = $state.raw<{ pointerId: number; startX: number; travel: number } | null>(null);
	/** Where the dragged thumb is along the track, in px; null while nothing drags it. */
	let dragOffset = $state<number | null>(null);
	/** How far along the track the dragged thumb is, in percent: the colours follow it. */
	let dragProgress = $derived(
		drag && dragOffset !== null && drag.travel > 0
			? Math.round((dragOffset / drag.travel) * PERCENT)
			: null
	);
	// the click the browser sends after a drag would flip the switch again
	let swallowClick = false;
	// the click this component sends itself, to flip the switch the way a real one does
	let isOwnClick = false;

	function handlePointerDown(event: PointerEvent): void {
		if (disabled || !ref || !thumbRef || (event.pointerType === 'mouse' && event.button !== 0)) {
			return;
		}

		const { paddingLeft, paddingRight } = getComputedStyle(ref);

		drag = {
			pointerId: event.pointerId,
			startX: event.clientX,
			// the track's inner width less its inset and the thumb: how far the thumb can go
			travel:
				ref.clientWidth - parseFloat(paddingLeft) - parseFloat(paddingRight) - thumbRef.offsetWidth
		};
	}

	function handlePointerMove(event: PointerEvent): void {
		if (!drag || event.pointerId !== drag.pointerId) return;

		const moved = event.clientX - drag.startX;

		if (dragOffset === null) {
			if (Math.abs(moved) < DRAG_THRESHOLD_PX) return;

			// from here on the moves are the switch's, wherever the pointer goes; a pointer that
			// is already gone cannot be captured, and the drag goes on without it
			try {
				ref?.setPointerCapture(drag.pointerId);
			} catch {
				// nothing to capture
			}
		}

		const start = checked ? drag.travel : 0;

		dragOffset = Math.min(Math.max(start + moved, 0), drag.travel);
	}

	function handlePointerEnd(event: PointerEvent): void {
		if (!drag || event.pointerId !== drag.pointerId) return;

		const { travel } = drag;
		const offset = dragOffset;

		drag = null;
		dragOffset = null;

		if (offset === null) return;

		// a drag that was cancelled (a scroll took over) leaves the switch as it was
		const shouldBeChecked = event.type === 'pointercancel' ? checked : offset > travel / 2;

		swallowClick = true;
		setTimeout(() => (swallowClick = false), CLICK_AFTER_DRAG_MS);

		if (shouldBeChecked !== checked) {
			// a click, so the change goes the way every other one does: bound value and callbacks
			isOwnClick = true;
			ref?.click();
			isOwnClick = false;
		}
	}

	function handleClickCapture(event: MouseEvent): void {
		if (!swallowClick || isOwnClick) return;

		swallowClick = false;
		event.preventDefault();
		event.stopPropagation();
	}
</script>

<SwitchPrimitive.Root
	bind:checked
	bind:ref
	class={cn(
		'peer group/switch inline-flex h-4.5 w-9 px-[1.5px] data-[size=md]:px-0.5 data-[size=lg]:px-0.75 data-[size=md]:h-5.5 data-[size=md]:w-11 data-[size=lg]:h-7 data-[size=lg]:w-14 shrink-0 cursor-pointer touch-pan-y items-center rounded-full border border-transparent bg-(--surface-muted) shadow-(--elevation-inset) transition-all outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-50 data-[state=checked]:bg-fill-info',
		dragProgress !== null && 'transition-none',
		className
	)}
	data-size={size}
	data-slot="switch"
	style={dragProgress === null
		? undefined
		: `background-color: color-mix(in oklab, var(--fill-info) ${dragProgress}%, var(--surface-muted));`}
	{disabled}
	{...restProps}
	onclickcapture={handleClickCapture}
	onpointercancel={handlePointerEnd}
	onpointerdown={handlePointerDown}
	onpointermove={handlePointerMove}
	onpointerup={handlePointerEnd}
>
	<!-- while it is dragged the thumb sits where the pointer put it, with no transition to lag behind -->
	<SwitchPrimitive.Thumb
		bind:ref={thumbRef}
		class={cn(
			'pointer-events-none block h-3.25 w-4.75 group-data-[size=md]/switch:h-4 group-data-[size=md]/switch:w-5.75 group-data-[size=lg]/switch:h-5 group-data-[size=lg]/switch:w-7.5 rounded-full bg-(--surface-lifted) shadow-(--elevation-control) ring-0 transition-transform data-[state=checked]:translate-x-3 group-data-[size=md]/switch:data-[state=checked]:translate-x-3.75 group-data-[size=lg]/switch:data-[state=checked]:translate-x-4.5 data-[state=checked]:bg-(--switch-thumb-on) data-[state=unchecked]:translate-x-0',
			dragOffset !== null && 'transition-none'
		)}
		data-slot="switch-thumb"
		style={dragOffset === null || dragProgress === null
			? undefined
			: `translate: ${dragOffset}px 0; transform: none; background-color: color-mix(in oklab, var(--switch-thumb-on) ${dragProgress}%, var(--surface-lifted));`}
	/>
</SwitchPrimitive.Root>
