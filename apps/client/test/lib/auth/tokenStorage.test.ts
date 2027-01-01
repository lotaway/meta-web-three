import * as SecureStore from 'expo-secure-store'
import { clearToken, DEFAULT_TOKEN_TTL_MS, getToken, purgeExpiredToken, setToken } from '@/lib/auth/tokenStorage'

jest.mock('expo-secure-store', () => ({
  getItemAsync: jest.fn(),
  setItemAsync: jest.fn(),
  deleteItemAsync: jest.fn(),
}))

const TOKEN_KEY = 'meta_web_three_auth_token'
const EXPIRES_AT_KEY = 'meta_web_three_auth_token_expires_at'

const getItem = SecureStore.getItemAsync as jest.Mock
const setItem = SecureStore.setItemAsync as jest.Mock
const deleteItem = SecureStore.deleteItemAsync as jest.Mock

describe('tokenStorage', () => {
  beforeEach(() => {
    jest.clearAllMocks()
    getItem.mockImplementation((key: string) =>
      Promise.resolve(
        key === TOKEN_KEY ? 'stored-token' : String(Date.now() + DEFAULT_TOKEN_TTL_MS),
      ),
    )
    setItem.mockResolvedValue(undefined)
    deleteItem.mockResolvedValue(undefined)
  })

  it('reads a valid token', async () => {
    await expect(getToken()).resolves.toBe('stored-token')
    expect(getItem).toHaveBeenCalledWith(TOKEN_KEY)
  })

  it('returns null for an expired token without mutating storage', async () => {
    const past = String(Date.now() - 1000)
    getItem.mockImplementation((key: string) =>
      Promise.resolve(key === TOKEN_KEY ? 'stored-token' : past),
    )

    await expect(getToken()).resolves.toBeNull()
    expect(deleteItem).not.toHaveBeenCalled()
  })

  it('purges an expired token explicitly', async () => {
    getItem.mockImplementation((key: string) =>
      Promise.resolve(key === EXPIRES_AT_KEY ? String(Date.now() - 1000) : null),
    )

    await purgeExpiredToken()
    expect(deleteItem).toHaveBeenCalledWith(TOKEN_KEY)
    expect(deleteItem).toHaveBeenCalledWith(EXPIRES_AT_KEY)
  })

  it('persists the token with an expiry using the default TTL', async () => {
    const now = Date.now()
    jest.spyOn(Date, 'now').mockReturnValue(now)
    await setToken('new-token')

    expect(setItem).toHaveBeenCalledWith(TOKEN_KEY, 'new-token')
    expect(setItem).toHaveBeenCalledWith(EXPIRES_AT_KEY, String(now + DEFAULT_TOKEN_TTL_MS))
    jest.restoreAllMocks()
  })

  it('honours a custom TTL', async () => {
    const now = Date.now()
    jest.spyOn(Date, 'now').mockReturnValue(now)
    await setToken('new-token', 1000)

    expect(setItem).toHaveBeenCalledWith(EXPIRES_AT_KEY, String(now + 1000))
    jest.restoreAllMocks()
  })

  it('removes both keys on clear', async () => {
    await clearToken()
    expect(deleteItem).toHaveBeenCalledWith(TOKEN_KEY)
    expect(deleteItem).toHaveBeenCalledWith(EXPIRES_AT_KEY)
  })
})
