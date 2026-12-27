import { onBeforeUnmount, onMounted, ref, type Ref } from 'vue'
import { useUserStore } from '@/stores/user'
import type {
  Alert,
  DigitalTwinDevice,
  ProductionLine,
  StatsSummary,
  Workshop,
} from '@/apis/digitalTwin'
import {
  applyAgvPositionUpdated,
  applyAlertAcknowledged,
  applyAlertCreated,
  applyAlertResolved,
  applyDevicePositionUpdated,
  applyDeviceRegistered,
  applyDeviceStatusChanged,
  applyProductionLineCreated,
  applyProductionOutput,
  applyWorkshopCreated,
  createEventDedupState,
  DigitalTwinEventType,
  isStaleEvent,
  nextDedupState,
  type DigitalTwinEvent,
  type ProductionOutputData,
} from '@/utils/digitalTwinEvents'

function buildWsUrl(token: string): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const host = import.meta.env.VITE_WS_HOST || window.location.hostname
  const port = import.meta.env.VITE_WS_PORT || '10081'
  return `${protocol}//${host}:${port}/factory-service/ws/digital-twin?token=${encodeURIComponent(token)}`
}

export function useDigitalTwinEvents(
  alerts: Ref<Alert[]>,
  stats: Ref<StatsSummary>,
  devices: Ref<DigitalTwinDevice[]>,
  workshops: Ref<Workshop[]>,
  lines: Ref<ProductionLine[]>,
) {
  const userStore = useUserStore()
  const connected = ref(false)
  let socket: WebSocket | null = null
  let reconnectTimer: ReturnType<typeof setTimeout> | null = null
  let active = true
  let dedup = createEventDedupState()

  function handleMessage(raw: string) {
    let event: DigitalTwinEvent
    try {
      event = JSON.parse(raw) as DigitalTwinEvent
    } catch {
      return
    }
    if (!event.data?.eventId || isStaleEvent(event, dedup)) return
    dedup = nextDedupState(event, dedup)

    switch (event.type) {
      case DigitalTwinEventType.DEVICE_REGISTERED:
        devices.value = applyDeviceRegistered(event, devices.value)
        break
      case DigitalTwinEventType.DEVICE_STATUS_CHANGED:
        devices.value = applyDeviceStatusChanged(event, devices.value)
        break
      case DigitalTwinEventType.DEVICE_POSITION_UPDATED:
        devices.value = applyDevicePositionUpdated(event, devices.value)
        break
      case DigitalTwinEventType.AGV_POSITION_UPDATED:
        devices.value = applyAgvPositionUpdated(event, devices.value)
        break
      case DigitalTwinEventType.WORKSHOP_CREATED:
        workshops.value = applyWorkshopCreated(event, workshops.value)
        break
      case DigitalTwinEventType.PRODUCTION_LINE_CREATED:
        lines.value = applyProductionLineCreated(event, lines.value)
        break
      case DigitalTwinEventType.ALERT_CREATED:
        alerts.value = applyAlertCreated(event, alerts.value)
        break
      case DigitalTwinEventType.ALERT_ACKNOWLEDGED:
        alerts.value = applyAlertAcknowledged(event, alerts.value)
        break
      case DigitalTwinEventType.ALERT_RESOLVED:
        alerts.value = applyAlertResolved(event, alerts.value)
        break
      case DigitalTwinEventType.PRODUCTION_OUTPUT_UPDATED:
        stats.value = applyProductionOutput(
          event as DigitalTwinEvent<ProductionOutputData>,
          stats.value,
        )
        break
    }
  }

  function connect() {
    if (!active || socket?.readyState === WebSocket.OPEN || socket?.readyState === WebSocket.CONNECTING) return
    const token = userStore.userInfo.token
    if (!token) return

    const currentSocket = new WebSocket(buildWsUrl(token))
    socket = currentSocket
    currentSocket.onopen = () => {
      if (socket === currentSocket) connected.value = true
    }
    currentSocket.onmessage = (msg) => handleMessage(String(msg.data))
    currentSocket.onclose = () => {
      if (socket === currentSocket) {
        socket = null
        connected.value = false
      }
      if (active) reconnectTimer = setTimeout(connect, 3000)
    }
    currentSocket.onerror = () => currentSocket.close()
  }

  function disconnect() {
    active = false
    if (reconnectTimer) clearTimeout(reconnectTimer)
    reconnectTimer = null
    const currentSocket = socket
    socket = null
    connected.value = false
    currentSocket?.close()
  }

  onMounted(connect)
  onBeforeUnmount(disconnect)

  return { connected, disconnect }
}
