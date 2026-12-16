/** The size of a prompt that did not fit, and the model's context, as llama-server reports them. */
export interface ContextOverflowInfo {
  n_prompt_tokens: number;
  n_ctx: number;
}

/**
 * The request did not fit the model's context, or the response ran into its end. Clients throw it so an app can
 * tell it from other errors: compacting the conversation and running again can recover from it.
 */
export class ContextOverflowError extends Error {
  readonly contextInfo?: ContextOverflowInfo;

  constructor(message: string, contextInfo?: ContextOverflowInfo) {
    super(message);
    this.name = "ContextOverflowError";
    this.contextInfo = contextInfo;
  }
}

export function isContextOverflowError(error: unknown): error is ContextOverflowError {
  return error instanceof ContextOverflowError;
}
