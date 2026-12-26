import React from 'react'
import { NotificationsView } from '@/components/notifications/NotificationsView'
import { useNotificationsController } from '@/hooks/useNotificationsController'

export default function NotificationsScreen() {
  return <NotificationsView {...useNotificationsController()} />
}
