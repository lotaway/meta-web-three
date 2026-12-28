import { useState, useCallback, useEffect, useRef } from 'react'
import { useAuth } from '@/contexts/AuthContext'
import { apiClient } from '@/lib/api'
import { assertSuccess } from '@/lib/api/errors'

export interface Conversation {
  id: string
  sessionId: string
  customerId: number
  agentId: number | null
  status: string
  channel: string
  productId: number | null
  orderId: number | null
  createTime: string
  satisfactionScore: number | null
}

export interface CsMessage {
  id: string
  sessionId: string
  messageId: string
  senderType: string
  senderId: number
  msgType: string
  content: string
  timestamp: string
  readStatus: boolean
}

interface ApiResponse<T> {
  code: string
  message?: string
  data: T
}

export function useConversation() {
  const { userId, isLoading: authLoading } = useAuth()
  const [conversations, setConversations] = useState<Conversation[]>([])
  const [loading, setLoading] = useState(true)
  const currentUserId = useRef(userId)
  currentUserId.current = userId
  const conversationRequestId = useRef(0)

  const fetchMyConversations = useCallback(async () => {
    if (authLoading) return
    const requestId = ++conversationRequestId.current
    const requestUserId = userId
    if (!requestUserId) {
      setConversations([])
      setLoading(false)
      return
    }
    setLoading(true)
    try {
      const response = await apiClient.get<ApiResponse<Conversation[]>>('/cs/conversation/my')
      assertSuccess(response)
      if (requestId === conversationRequestId.current && currentUserId.current === requestUserId) {
        setConversations(response.data ?? [])
      }
    } catch (error: unknown) {
      if (requestId === conversationRequestId.current && currentUserId.current === requestUserId) {
        console.error('Failed to load conversations:', error)
        setConversations([])
      }
    } finally {
      if (requestId === conversationRequestId.current) setLoading(false)
    }
  }, [authLoading, userId])

  const createConversation = useCallback(async (
    channel: string,
    productId?: number,
    orderId?: number
  ): Promise<Conversation | null> => {
    const requestUserId = userId
    if (!requestUserId) return null
    try {
      const response = await apiClient.post<ApiResponse<Conversation>>('/cs/conversation/create', {
        channel,
        productId,
        orderId
      })
      assertSuccess(response)
      if (response.data && currentUserId.current === requestUserId) {
        setConversations(previous => [response.data, ...previous])
        return response.data
      }
      return null
    } catch (error: unknown) {
      console.error('Failed to create conversation:', error)
      return null
    }
  }, [userId])

  const fetchMessages = useCallback(async (sessionId: string): Promise<CsMessage[]> => {
    if (!userId) return []
    try {
      const response = await apiClient.get<ApiResponse<CsMessage[]>>('/cs/message/list?sessionId=' + encodeURIComponent(sessionId))
      assertSuccess(response)
      return currentUserId.current === userId ? response.data ?? [] : []
    } catch (error: unknown) {
      console.error('Failed to load conversation messages:', error)
      return []
    }
  }, [userId])

  const sendMessage = useCallback(async (
    sessionId: string,
    msgType: string,
    content: string
  ): Promise<CsMessage | null> => {
    if (!userId) return null
    try {
      const response = await apiClient.post<ApiResponse<CsMessage>>('/cs/message/send', {
        sessionId,
        senderType: 'CUSTOMER',
        senderId: userId,
        msgType,
        content
      })
      assertSuccess(response)
      return currentUserId.current === userId ? response.data ?? null : null
    } catch (error: unknown) {
      console.error('Failed to send conversation message:', error)
      return null
    }
  }, [userId])

  const closeConversation = useCallback(async (sessionId: string) => {
    if (!userId) return
    try {
      const response = await apiClient.post<ApiResponse<void>>('/cs/conversation/close?sessionId=' + encodeURIComponent(sessionId), {})
      assertSuccess(response)
      if (currentUserId.current === userId) {
        setConversations(previous => previous.filter(conversation => conversation.sessionId !== sessionId))
      }
    } catch (error: unknown) {
      console.error('Failed to close conversation:', error)
    }
  }, [userId])

  const rateConversation = useCallback(async (sessionId: string, score: number) => {
    if (!userId) return
    try {
      const response = await apiClient.post<ApiResponse<void>>('/cs/conversation/rate?sessionId=' + encodeURIComponent(sessionId) + '&score=' + score, {})
      assertSuccess(response)
    } catch (error: unknown) {
      console.error('Failed to rate conversation:', error)
    }
  }, [userId])

  useEffect(() => {
    conversationRequestId.current += 1
    setConversations([])
    setLoading(Boolean(userId) || authLoading)
    void fetchMyConversations()
    return () => {
      conversationRequestId.current += 1
    }
  }, [authLoading, fetchMyConversations, userId])

  return {
    conversations,
    loading,
    fetchMyConversations,
    createConversation,
    fetchMessages,
    sendMessage,
    closeConversation,
    rateConversation
  }
}
