// The registry is the only door between the core and an extension: what an
// extension contributes is there once it is active, all of it or none.

import { ToolSource } from '#lib/enums/index.ts';
import type {
	Extension,
	ExtensionManifest,
	FlowHook,
	ToolProvider
} from '#lib/extensions/index.ts';
import { ExtensionRegistry } from '#lib/extensions/index.ts';
import { describe, expect, it, vi } from 'vitest';

function makeProvider(): ToolProvider {
	return {
		entries: () => [],
		execute: async () => ({ content: '', isError: false }),
		isConfigured: () => true,
		source: ToolSource.MCP
	};
}

function makeManifest(extension: Extension, id = 'test'): ExtensionManifest {
	return { id, load: async () => ({ default: extension }) };
}

describe('ExtensionRegistry', () => {
	it('holds what an active extension contributes, per point', async () => {
		const registry = new ExtensionRegistry();
		const provider = makeProvider();
		const hook: FlowHook = () => {};

		registry.register(
			makeManifest({
				activate(ctx) {
					ctx.contribute('tools', provider);
					ctx.contribute('flow', hook);
				}
			})
		);

		expect(registry.contributions('tools')).toEqual([]);

		await registry.activateAll();

		expect(registry.contributions('tools')).toEqual([provider]);
		expect(registry.contributions('flow')).toEqual([hook]);
	});

	it("loads an extension's code only when it is activated, and once", async () => {
		const registry = new ExtensionRegistry();
		const load = vi.fn(async () => ({
			default: { activate: (ctx) => ctx.contribute('tools', makeProvider()) } as Extension
		}));

		registry.register({ id: 'test', load });

		expect(load).not.toHaveBeenCalled();

		await registry.activate('test');
		await registry.activate('test');

		expect(load).toHaveBeenCalledOnce();
		expect(registry.contributions('tools')).toHaveLength(1);
	});

	it('keeps the contributions in registration order, whatever order they activate in', async () => {
		const registry = new ExtensionRegistry();
		const first = makeProvider();
		const second = makeProvider();

		registry.register(makeManifest({ activate: (ctx) => ctx.contribute('tools', first) }, 'a'));
		registry.register(makeManifest({ activate: (ctx) => ctx.contribute('tools', second) }, 'b'));
		await registry.activate('b');
		await registry.activate('a');

		expect(registry.contributions('tools')).toEqual([first, second]);
	});

	it('adds nothing of an extension that fails to activate', async () => {
		const registry = new ExtensionRegistry();
		const error = vi.spyOn(console, 'error').mockImplementation(() => {});

		registry.register(
			makeManifest({
				activate(ctx) {
					ctx.contribute('tools', makeProvider());

					throw new Error('broken');
				}
			})
		);
		await registry.activateAll();

		expect(registry.contributions('tools')).toEqual([]);
		expect(error).toHaveBeenCalled();
		error.mockRestore();
	});

	it("takes an extension's contributions out when it is deactivated", async () => {
		const registry = new ExtensionRegistry();
		const provider = makeProvider();

		registry.register(makeManifest({ activate: (ctx) => ctx.contribute('tools', provider) }));
		await registry.activateAll();
		registry.deactivate('test');

		expect(registry.contributions('tools')).toEqual([]);

		await registry.activate('test');

		expect(registry.contributions('tools')).toEqual([provider]);
	});

	it('refuses an extension registered twice', () => {
		const registry = new ExtensionRegistry();

		registry.register(makeManifest({ activate() {} }));

		expect(() => registry.register(makeManifest({ activate() {} }))).toThrow(/already registered/);
	});
});
