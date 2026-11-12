/**
 * extensions - The extension registry
 *
 * Knows the extensions the app was composed with, activates them at startup,
 * and holds what they contribute to each extension point. The core reads
 * contributions from here and never imports an extension's code.
 */

import type { ExtensionContext, ExtensionManifest, ExtensionPoint, ExtensionPoints } from './types';

interface Contribution {
	owner: string;
	point: ExtensionPoint;
	value: unknown;
}

class ExtensionRegistry {
	private _contributions = $state.raw<Contribution[]>([]);
	// bookkeeping, deliberately not reactive
	private activeIds: string[] = [];
	private manifests: ExtensionManifest[] = [];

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

			await module.default.activate(ctx);
			this._contributions = [...this._contributions, ...added];
		} catch (error) {
			console.error(`[extensions] "${id}" failed to activate:`, error);

			this.activeIds = this.activeIds.filter((active) => active !== id);
		}
	}

	/** Activate every registered extension. Called once at startup; resolves when all settled. */
	async activateAll(): Promise<void> {
		await Promise.all(this.manifests.map((manifest) => this.activate(manifest.id)));
	}

	/** What the active extensions contribute to a point, in activation order. Reactive. */
	contributions<P extends ExtensionPoint>(point: P): ExtensionPoints[P][] {
		return this._contributions
			.filter((contribution) => contribution.point === point)
			.map((contribution) => contribution.value as ExtensionPoints[P]);
	}

	/** Take an extension's contributions out again, e.g. between tests. */
	deactivate(id: string): void {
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
