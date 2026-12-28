import { useCallback, useEffect, useRef, useState } from 'react'
import { cartApi } from '@/api/generated'
import type { CartItemDTO } from '@/src/generated/api/models'
import { useAuth } from '@/contexts/AuthContext'
import { ApiError, ErrorCodes } from '@/lib/api/errors'

export interface UseCartResult {
  items: CartItemDTO[]
  loading: boolean
  error: string | null
  fetchCart: () => Promise<void>
  addItem: (item: CartItemDTO) => Promise<number>
  updateQuantity: (id: number, quantity: number) => Promise<number>
  removeItems: (ids: number[]) => Promise<number>
  clearCart: () => Promise<number>
}

function requireUserId(userId: number | null) {
  if (!userId) throw new ApiError('Authentication required', ErrorCodes.USER_TOKEN_INVALID, 401)
  return userId
}

export function useCart(): UseCartResult {
  const { userId, isLoading: authLoading } = useAuth()
  const [items, setItems] = useState<CartItemDTO[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const requestIdRef = useRef(0)
  const currentUserIdRef = useRef(userId)
  currentUserIdRef.current = userId

  useEffect(() => {
    requestIdRef.current += 1
    setItems([])
    setError(null)
    setLoading(authLoading)
    return () => {
      requestIdRef.current += 1
    }
  }, [authLoading, userId])

  const fetchCart = useCallback(async () => {
    const requestId = ++requestIdRef.current
    if (authLoading || currentUserIdRef.current !== userId) return
    if (!userId) {
      setItems([])
      setError(null)
      setLoading(false)
      return
    }
    setLoading(true)
    setError(null)
    try {
      const response = await cartApi.list15({ xUserId: userId })
      if (requestId === requestIdRef.current && currentUserIdRef.current === userId) {
        setItems(response.data ?? [])
      }
    } catch (error: unknown) {
      if (requestId === requestIdRef.current && currentUserIdRef.current === userId) {
        setError(error instanceof Error ? error.message : 'Failed to fetch cart')
      }
    } finally {
      if (requestId === requestIdRef.current && currentUserIdRef.current === userId) {
        setLoading(false)
      }
    }
  }, [authLoading, userId])

  const addItem = useCallback(async (item: CartItemDTO) => {
    const currentUserId = requireUserId(userId)
    const isCurrentUser = () => currentUserIdRef.current === currentUserId
    if (!isCurrentUser()) throw new ApiError('Cart account changed', ErrorCodes.USER_TOKEN_INVALID, 401)
    setLoading(true)
    setError(null)
    try {
      const response = await cartApi.add({
        xUserId: currentUserId,
        cartItemDTO: item,
      })
      const cartItemId = response.data
      if (typeof cartItemId !== 'number' || !Number.isSafeInteger(cartItemId) || cartItemId <= 0) {
        throw new Error('Invalid cart item response')
      }
      await fetchCart()
      return cartItemId
    } catch (error: unknown) {
      if (isCurrentUser()) setError(error instanceof Error ? error.message : 'Failed to add item')
      throw error
    } finally {
      if (isCurrentUser()) setLoading(false)
    }
  }, [fetchCart, userId])

  const updateQuantity = useCallback(async (id: number, quantity: number) => {
    const currentUserId = requireUserId(userId)
    const isCurrentUser = () => currentUserIdRef.current === currentUserId
    if (!isCurrentUser()) throw new ApiError('Cart account changed', ErrorCodes.USER_TOKEN_INVALID, 401)
    setLoading(true)
    setError(null)
    try {
      const response = await cartApi.updateQuantity({
        xUserId: currentUserId,
        id,
        quantity,
      })
      const result = response.data ?? 0
      if (result > 0) await fetchCart()
      return result
    } catch (error: unknown) {
      if (isCurrentUser()) setError(error instanceof Error ? error.message : 'Failed to update quantity')
      throw error
    } finally {
      if (isCurrentUser()) setLoading(false)
    }
  }, [fetchCart, userId])

  const removeItems = useCallback(async (ids: number[]) => {
    const currentUserId = requireUserId(userId)
    const isCurrentUser = () => currentUserIdRef.current === currentUserId
    if (!isCurrentUser()) throw new ApiError('Cart account changed', ErrorCodes.USER_TOKEN_INVALID, 401)
    setLoading(true)
    setError(null)
    try {
      const response = await cartApi.delete14({
        xUserId: currentUserId,
        ids,
      })
      const result = response.data ?? 0
      if (result > 0) await fetchCart()
      return result
    } catch (error: unknown) {
      if (isCurrentUser()) setError(error instanceof Error ? error.message : 'Failed to remove items')
      throw error
    } finally {
      if (isCurrentUser()) setLoading(false)
    }
  }, [fetchCart, userId])

  const clearCart = useCallback(async () => {
    const currentUserId = requireUserId(userId)
    const isCurrentUser = () => currentUserIdRef.current === currentUserId
    if (!isCurrentUser()) throw new ApiError('Cart account changed', ErrorCodes.USER_TOKEN_INVALID, 401)
    setLoading(true)
    setError(null)
    try {
      const response = await cartApi.clear({ xUserId: currentUserId })
      const result = response.data ?? 0
      if (result > 0 && isCurrentUser()) setItems([])
      return result
    } catch (error: unknown) {
      if (isCurrentUser()) setError(error instanceof Error ? error.message : 'Failed to clear cart')
      throw error
    } finally {
      if (isCurrentUser()) setLoading(false)
    }
  }, [userId])

  return {
    items,
    loading,
    error,
    fetchCart,
    addItem,
    updateQuantity,
    removeItems,
    clearCart,
  }
}
