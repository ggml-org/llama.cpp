/**
 * extensions - The extension registry
 *
 * Knows the extensions the app was composed with, activates them at startup,
 * and holds what they contribute to each extension point. The core reads
 * contributions from here and never imports an extension's code.
 */

import type {
	ExtensionContext,
	ExtensionDispose,
	ExtensionManifest,
	ExtensionPoint,
	ExtensionPoints
} from '#lib/extensions/types.ts';

interface Contribution {
	owner: string;
	point: ExtensionPoint;
	value: unknown;
}

class ExtensionRegistry {
	private _contributions = $state.raw<Contribution[]>([]);
	private _settled: Promise<void> = Promise.resolve();
	// bookkeeping, deliberately not reactive
	private activeIds: string[] = [];
	// eslint-disable-next-line svelte/prefer-svelte-reactivity
	private disposers = new Map<string, ExtensionDispose>();
	private manifests: ExtensionManifest[] = [];

	/** Resolves once the startup activation has settled; at once when none was started. */
	get settled(): Promise<void> {
		return this._settled;
	}

	/**
	 * Load an extension's code and add what it contributes, all at once: one
	 * that fails to load or activate adds nothing. Activating it again does nothing.
	 */
	async activate(id: string): Promise<void> {
		const manifest = this.manifests.find((m) => m.id === id);

		if (!manifest || this.activeIds.includes(id)) return;

		this.activeIds.push(id);

		const added: Contribution[] = [];
		const ctx: ExtensionContext = {
			contribute: (point, value) => void added.push({ owner: id, point, value })
		};

		try {
			const module = await manifest.load();
			const dispose = await module.default.activate(ctx);

			if (dispose) this.disposers.set(id, dispose);

			this._contributions = [...this._contributions, ...added];
		} catch (error) {
			console.error(`[extensions] "${id}" failed to activate:`, error);

			this.activeIds = this.activeIds.filter((active) => active !== id);
		}
	}

	/** Activate every registered extension. Called once at startup; resolves when all settled. */
	activateAll(): Promise<void> {
		const activations = this.manifests.map((manifest) => this.activate(manifest.id));

		this._settled = Promise.all(activations).then(() => undefined);

		return this._settled;
	}

	/**
	 * What the active extensions contribute to a point, in the order they were registered, which
	 * activating them all at once does not keep. Reactive.
	 */
	contributions<P extends ExtensionPoint>(point: P): ExtensionPoints[P][] {
		// an owner that is not registered comes last
		const order = (owner: string) => {
			const index = this.manifests.findIndex((m) => m.id === owner);

			return index === -1 ? this.manifests.length : index;
		};

		return this._contributions
			.filter((contribution) => contribution.point === point)
			.sort((a, b) => order(a.owner) - order(b.owner))
			.map((contribution) => contribution.value as ExtensionPoints[P]);
	}

	/** Stop an extension and take its contributions out again, e.g. between tests. */
	deactivate(id: string): void {
		this.disposers.get(id)?.();
		this.disposers.delete(id);
		this.activeIds = this.activeIds.filter((active) => active !== id);
		this._contributions = this._contributions.filter((contribution) => contribution.owner !== id);
	}

	/** Make an extension known. Its code is not loaded until it is activated. */
	register(manifest: ExtensionManifest): void {
		if (this.manifests.some((m) => m.id === manifest.id)) {
			throw new Error(`Extension "${manifest.id}" is already registered`);
		}

		this.manifests.push(manifest);
	}
}

export { ExtensionRegistry };

export const extensions = new ExtensionRegistry();
