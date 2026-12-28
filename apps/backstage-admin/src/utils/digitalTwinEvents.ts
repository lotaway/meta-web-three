import type { Alert, DigitalTwinDevice, StatsSummary } from '@/apis/digitalTwin'

export const DigitalTwinEventType = {
  DEVICE_STATUS_CHANGED: 'DEVICE_STATUS_CHANGED',
  ALERT_ACKNOWLEDGED: 'ALERT_ACKNOWLEDGED',
  ALERT_RESOLVED: 'ALERT_RESOLVED',
  DEVICE_POSITION_UPDATED: 'DEVICE_POSITION_UPDATED',
  PRODUCTION_OUTPUT_UPDATED: 'PRODUCTION_OUTPUT_UPDATED',
  ALERT_CREATED: 'ALERT_CREATED',
  AGV_POSITION_UPDATED: 'AGV_POSITION_UPDATED',
} as const

export type DigitalTwinEventTypeName =
  (typeof DigitalTwinEventType)[keyof typeof DigitalTwinEventType]

export interface DigitalTwinEvent<T = Record<string, unknown>> {
  type: DigitalTwinEventTypeName
  data: T & {
    eventId: string
    eventType: string
    timestamp: number
  }
}

export interface DeviceStatusChangedData {
  deviceCode: string
  status: string
}

export interface DevicePositionUpdatedData {
  deviceCode: string
  position: { x: number; y: number; z: number }
  rotation?: number | null
}

export interface AlertAcknowledgedData {
  id: number
  status: string
  acknowledgedBy: string
  acknowledgedAt: string
}

export interface AlertResolvedData {
  id: number
  status: string
}

export interface AlertCreatedData {
  alertId: number
  alertCode: string
  deviceCode: string
  workshopId: string
  level: string
  type: string
  title: string
  description: string
  status: string
  occurredAt: string
  createdAt: string
}

export interface ProductionOutputData {
  lineCode: string
  output: number
  stats: StatsSummary
}

export interface EventDedupState {
  lastTimestamp: number
  seenIds: string[]
}

export function isStaleEvent(event: DigitalTwinEvent, state: EventDedupState): boolean {
  if (event.data.timestamp < state.lastTimestamp) return true
  return state.seenIds.includes(event.data.eventId)
}

export function applyDeviceStatusChanged(event: DigitalTwinEvent<DeviceStatusChangedData>, devices: DigitalTwinDevice[]): DigitalTwinDevice[] {
  return devices.map(device => device.deviceCode === event.data.deviceCode
    ? { ...device, status: event.data.status }
    : device)
}

export function applyDevicePositionUpdated(event: DigitalTwinEvent<DevicePositionUpdatedData>, devices: DigitalTwinDevice[]): DigitalTwinDevice[] {
  const { deviceCode, position, rotation } = event.data
  return devices.map(device => device.deviceCode === deviceCode
    ? {
        ...device,
        positionX: position.x,
        positionY: position.y,
        positionZ: position.z,
        rotation: rotation ?? device.rotation,
      }
    : device)
}

export function applyAlertAcknowledged(event: DigitalTwinEvent<AlertAcknowledgedData>, alerts: Alert[]): Alert[] {
  const { id, status, acknowledgedBy, acknowledgedAt } = event.data
  return alerts.map(alert => alert.id === id
    ? { ...alert, status, acknowledgedBy, acknowledgedAt }
    : alert)
}

export function applyAlertResolved(event: DigitalTwinEvent<AlertResolvedData>, alerts: Alert[]): Alert[] {
  return alerts.filter(alert => alert.id !== event.data.id)
}

export function applyAlertCreated(event: DigitalTwinEvent<AlertCreatedData>, alerts: Alert[]): Alert[] {
  const data = event.data
  const alert: Alert = {
    id: data.alertId,
    alertCode: data.alertCode,
    deviceCode: data.deviceCode,
    workshopId: data.workshopId,
    level: data.level,
    type: data.type,
    title: data.title,
    description: data.description,
    status: data.status,
    solution: '',
    acknowledgedBy: '',
    resolvedBy: '',
    occurredAt: data.occurredAt,
    acknowledgedAt: '',
    resolvedAt: '',
    createdAt: data.createdAt,
  }
  if (alerts.some((item) => item.alertCode === alert.alertCode)) return alerts
  return [alert, ...alerts]
}

export function applyProductionOutput(event: DigitalTwinEvent<ProductionOutputData>, stats: StatsSummary): StatsSummary {
  return event.data.stats ?? stats
}

export function nextDedupState(event: DigitalTwinEvent, state: EventDedupState): EventDedupState {
  return {
    lastTimestamp: Math.max(state.lastTimestamp, event.data.timestamp),
    seenIds: [event.data.eventId, ...state.seenIds].slice(0, 200),
  }
}
