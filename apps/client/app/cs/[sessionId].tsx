import React, { useState, useEffect, useRef, useCallback } from 'react'
import { View, Text, FlatList, TextInput, TouchableOpacity, StyleSheet, KeyboardAvoidingView, Platform } from 'react-native'
import { Stack, useLocalSearchParams } from 'expo-router'
import { useTranslation } from 'react-i18next'
import { useConversation, CsMessage } from '@/hooks/useConversation'
import { useWebSocket } from '@/hooks/useWebSocket'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'

type AppColors = typeof Colors.light
type Translate = ReturnType<typeof useTranslation>['t']
type SetMessages = React.Dispatch<React.SetStateAction<CsMessage[]>>
type SetString = React.Dispatch<React.SetStateAction<string>>
type ChatOn = ReturnType<typeof useWebSocket>['on']
type ChatSend = ReturnType<typeof useWebSocket>['send']
type FlatListRef = React.RefObject<FlatList>
type RouteSessionId = string | undefined

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

function toText(value: unknown): string {
  if (typeof value === 'string') return value
  if (typeof value === 'number' && Number.isFinite(value)) return String(value)
  return ''
}

function buildIncomingMessage(value: unknown, sessionId: string): CsMessage {
  const data = asRecord(value)
  const messageId = toText(data?.messageId)
  const senderId = typeof data?.senderId === 'number' ? data.senderId : 0
  return {
    id: messageId || Date.now().toString(),
    sessionId,
    messageId,
    senderType: toText(data?.senderType) || 'AGENT',
    senderId,
    msgType: toText(data?.msgType) || 'TEXT',
    content: toText(data?.content),
    timestamp: toText(data?.timestamp) || new Date().toISOString(),
    readStatus: false,
  }
}

function buildSystemMessage(value: unknown, sessionId: string): CsMessage {
  const data = asRecord(value)
  return {
    id: Date.now().toString(),
    sessionId,
    messageId: '',
    senderType: 'SYSTEM',
    senderId: 0,
    msgType: 'SYSTEM',
    content: toText(data?.content),
    timestamp: new Date().toISOString(),
    readStatus: false,
  }
}

function registerChatListeners(sessionId: string, on: ChatOn, setMessages: SetMessages, setAgentName: SetString) {
  const unsub = on('NEW_MESSAGE', data => {
    setMessages(prev => [...prev, buildIncomingMessage(data, sessionId)])
  })
  const unsub2 = on('SESSION_ASSIGNED', data => {
    setAgentName(toText(asRecord(data)?.agentName))
  })
  const unsub3 = on('SYSTEM', data => {
    setMessages(prev => [...prev, buildSystemMessage(data, sessionId)])
  })
  return () => {
    unsub()
    unsub2()
    unsub3()
  }
}

