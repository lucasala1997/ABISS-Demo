/*
 * Operator mode of the GUI (I5): the page is opened with ?operator=1, and the gateway, started with --operator, printed a
 * random token at start. The page asks for that token once (a prompt) and keeps it for the session (sessionStorage); every
 * request of the operator carries it in X-Operator-Token. Without it the gateway treats the page as a visitor's.
 */

export const TOKEN_KEY = 'abiss-operator-token'
export const TOKEN_HEADER = 'X-Operator-Token'
export const TOKEN_PROMPT = 'Operator token (printed by the gateway at start):'

export interface TokenStore {
  getItem(key: string): string | null
  setItem(key: string, value: string): void
  removeItem(key: string): void
}

/** The session's storage, or null where there is none (tests, a blocked storage). */
function session(): TokenStore | null {
  try {
    return typeof sessionStorage === 'undefined' ? null : sessionStorage
  } catch {
    return null
  }
}

/** The page asks for operator mode: ?operator=1 (the gateway must also run with --operator, and the token be right). */
export const operatorRequested = (search: string) => new URLSearchParams(search).get('operator') === '1'

export function operatorToken(store: TokenStore | null = session()): string | null {
  try {
    return store?.getItem(TOKEN_KEY) || null
  } catch {
    return null
  }
}

/** Keeps the token for the session; null forgets it (a token the gateway did not accept). */
export function setOperatorToken(token: string | null, store: TokenStore | null = session()): void {
  try {
    if (token) store?.setItem(TOKEN_KEY, token)
    else store?.removeItem(TOKEN_KEY)
  } catch {
    // no storage: the token lasts as long as this call
  }
}

/** The headers of a request: the token when there is one. */
export const tokenHeaders = (token: string | null = operatorToken()): Record<string, string> => (token ? { [TOKEN_HEADER]: token } : {})

/** With ?operator=1: the stored token, else the operator's answer to the prompt (stored); null otherwise. */
export function askOperatorToken(
  search: string,
  ask: (message: string) => string | null = (m) => (typeof window === 'undefined' ? null : window.prompt(m)),
  store: TokenStore | null = session(),
): string | null {
  if (!operatorRequested(search)) return null
  const have = operatorToken(store)
  if (have) return have
  const answer = ask(TOKEN_PROMPT)?.trim()
  if (!answer) return null
  setOperatorToken(answer, store)
  return answer
}
