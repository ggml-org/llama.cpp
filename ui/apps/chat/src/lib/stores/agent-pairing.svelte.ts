import { serverUrl } from '#lib/utils/server-config.ts';

class AgentPairing {
	error = $state('');
	paired = $state(false);
	required = $state(false);
	restarted = $state(false);
	private code = '';

	get hasCode() {
		return !!this.code;
	}

	capture() {
		if (!location.hash.startsWith('#agent-pair=')) return;

		this.code = location.hash.slice('#agent-pair='.length);
		history.replaceState(history.state, '', location.pathname + location.search + '#/');
	}

	async check() {
		const response = await fetch(serverUrl('/agent/status'), {
			cache: 'no-store',
			credentials: 'include',
			redirect: 'error',
			signal: AbortSignal.timeout(10000)
		});

		if (!response.ok) throw new Error('Cannot check agent authentication');

		const status = await response.json();

		this.required = !status.authenticated;
		this.paired = status.paired;
		const key = `agent-startup:${new URL(serverUrl('/agent/status'), window.location.href).href}`;
		const previous = window.localStorage?.getItem(key);

		this.restarted = this.required && !!previous && previous !== status.startup;

		if (!this.required) {
			window.localStorage?.setItem(key, status.startup);
			this.error = '';
		}

		return !this.required;
	}

	async exchange() {
		if (this.code) {
			const code = this.code;

			this.code = '';
			await this.redeem(code);
		}
	}

	async issue() {
		const response = await fetch(serverUrl('/agent/token'), {
			credentials: 'include',
			method: 'POST',
			redirect: 'error'
		});

		if (!response.ok) throw new Error('Cannot generate a pairing code');

		const { token } = await response.json();

		return token as string;
	}

	async redeem(input: string) {
		const code = input.trim().split('#agent-pair=').at(-1) ?? '';

		this.error = '';
		try {
			const response = await fetch(serverUrl('/agent/auth'), {
				body: code,
				credentials: 'include',
				method: 'POST',
				redirect: 'error',
				signal: AbortSignal.timeout(10000)
			});

			if (response.ok) return true;

			this.error = 'Invalid or expired pairing code. Get a new code and try again.';
		} catch {
			this.error = 'Cannot reach the agent server.';
		}

		return false;
	}
}

export const agentPairing = new AgentPairing();
