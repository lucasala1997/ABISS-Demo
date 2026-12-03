import { describe, expect, it, vi } from 'vitest'
import { askOperatorToken, operatorToken, setOperatorToken, tokenHeaders, TOKEN_HEADER, type TokenStore } from './operator'

const memory = (): TokenStore & { data: Map<string, string> } => {
  const data = new Map<string, string>()
  return { data, getItem: (k) => data.get(k) ?? null, setItem: (k, v) => void data.set(k, v), removeItem: (k) => void data.delete(k) }
}

describe('the operator token (I5)', () => {
  it('is asked once with ?operator=1 and kept for the session', () => {
    const store = memory()
    const ask = vi.fn(() => '  tok-123  ')
    expect(askOperatorToken('?operator=1', ask, store)).toBe('tok-123')
    expect(askOperatorToken('?operator=1', ask, store)).toBe('tok-123')
    expect(ask).toHaveBeenCalledTimes(1)
    expect(operatorToken(store)).toBe('tok-123')
    expect(tokenHeaders('tok-123')).toEqual({ [TOKEN_HEADER]: 'tok-123' })
  })

  it('is never asked without ?operator=1, and an empty answer stores nothing', () => {
    const store = memory()
    const ask = vi.fn(() => '')
    expect(askOperatorToken('', ask, store)).toBeNull()
    expect(ask).not.toHaveBeenCalled()
    expect(askOperatorToken('?operator=1', ask, store)).toBeNull()
    expect(store.data.size).toBe(0)
    expect(tokenHeaders(null)).toEqual({})
  })

  it('a wrong token is forgotten, and a storage that throws is no token', () => {
    const store = memory()
    setOperatorToken('bad', store)
    setOperatorToken(null, store)
    expect(operatorToken(store)).toBeNull()
    const broken: TokenStore = {
      getItem: () => {
        throw new Error('blocked')
      },
      setItem: () => {
        throw new Error('blocked')
      },
      removeItem: () => {},
    }
    expect(operatorToken(broken)).toBeNull()
    expect(() => setOperatorToken('x', broken)).not.toThrow()
  })
})
