import type { Alert, DigitalTwinDevice, ProductionLine, StatsSummary, Workshop } from '@/apis/digitalTwin'

export const DigitalTwinEventType = {
  DEVICE_REGISTERED: 'DEVICE_REGISTERED',
  DEVICE_STATUS_CHANGED: 'DEVICE_STATUS_CHANGED',
  WORKSHOP_CREATED: 'WORKSHOP_CREATED',
  PRODUCTION_LINE_CREATED: 'PRODUCTION_LINE_CREATED',
  ALERT_ACKNOWLEDGED: 'ALERT_ACKNOWLEDGED',
  ALERT_RESOLVED: 'ALERT_RESOLVED',
  DEVICE_POSITION_UPDATED: 'DEVICE_POSITION_UPDATED',
  PRODUCTION_OUTPUT_UPDATED: 'PRODUCTION_OUTPUT_UPDATED',
  ALERT_CREATED: 'ALERT_CREATED',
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

export type DeviceRegisteredData = DigitalTwinDevice

export type WorkshopCreatedData = Workshop

export type ProductionLineCreatedData = ProductionLine

export interface DeviceStatusChangedData {
  deviceCode: string
  status: string
  stats?: StatsSummary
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
  stats?: StatsSummary
}

export interface AlertResolvedData {
  id: number
  status: string
  stats?: StatsSummary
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
  stats?: StatsSummary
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

function stripEventMetadata<T extends Record<string, unknown>>(data: T): Omit<T, 'eventId' | 'eventType' | 'timestamp'> {
  const result = { ...data }
  delete result.eventId
  delete result.eventType
  delete result.timestamp
  return result as Omit<T, 'eventId' | 'eventType' | 'timestamp'>
}

export function isStaleEvent(event: DigitalTwinEvent, state: EventDedupState): boolean {
  if (event.data.timestamp < state.lastTimestamp) return true
  return state.seenIds.includes(event.data.eventId)
}

export function applyDeviceRegistered(event: DigitalTwinEvent<DeviceRegisteredData>, devices: DigitalTwinDevice[]): DigitalTwinDevice[] {
  const deviceData = stripEventMetadata(event.data)
  const index = devices.findIndex(device => device.deviceCode === deviceData.deviceCode)
  if (index < 0) return [deviceData, ...devices]
  return devices.map(device => device.deviceCode === deviceData.deviceCode ? deviceData : device)
}

export function applyWorkshopCreated(event: DigitalTwinEvent<WorkshopCreatedData>, workshops: Workshop[]): Workshop[] {
  const workshopData = stripEventMetadata(event.data)
  const index = workshops.findIndex(workshop => workshop.id === workshopData.id)
  if (index < 0) return [workshopData, ...workshops]
  return workshops.map(workshop => workshop.id === workshopData.id ? workshopData : workshop)
}

export function applyProductionLineCreated(event: DigitalTwinEvent<ProductionLineCreatedData>, lines: ProductionLine[]): ProductionLine[] {
  const lineData = stripEventMetadata(event.data)
  const index = lines.findIndex(line => line.id === lineData.id)
  if (index < 0) return [lineData, ...lines]
  return lines.map(line => line.id === lineData.id ? lineData : line)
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

function toAlert(data: AlertCreatedData): Alert {
  return {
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
}

export function applyAlertCreated(event: DigitalTwinEvent<AlertCreatedData>, alerts: Alert[]): Alert[] {
  const alert = toAlert(event.data)
  if (alerts.some(item => item.alertCode === alert.alertCode)) return alerts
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
