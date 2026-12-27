import type {
  Alert,
  DigitalTwinDevice,
  ProductionLine,
  StatsSummary,
  Workshop,
} from '@/apis/digitalTwin'

export const DigitalTwinEventType = {
  DEVICE_REGISTERED: 'DEVICE_REGISTERED',
  DEVICE_STATUS_CHANGED: 'DEVICE_STATUS_CHANGED',
  DEVICE_POSITION_UPDATED: 'DEVICE_POSITION_UPDATED',
  WORKSHOP_CREATED: 'WORKSHOP_CREATED',
  PRODUCTION_LINE_CREATED: 'PRODUCTION_LINE_CREATED',
  PRODUCTION_OUTPUT_UPDATED: 'PRODUCTION_OUTPUT_UPDATED',
  ALERT_CREATED: 'ALERT_CREATED',
  ALERT_ACKNOWLEDGED: 'ALERT_ACKNOWLEDGED',
  ALERT_RESOLVED: 'ALERT_RESOLVED',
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

export interface EventDedupState {
  lastTimestamps: Record<string, number>
  seenIds: string[]
}

export function createEventDedupState(): EventDedupState {
  return { lastTimestamps: {}, seenIds: [] }
}

function eventScopeKey(event: DigitalTwinEvent): string {
  const data = event.data as Record<string, unknown>
  const entityId = data.deviceCode
    ?? data.agvCode
    ?? data.alertCode
    ?? data.alertId
    ?? data.lineCode
    ?? data.workshopCode
    ?? data.id
    ?? 'global'
  return `${event.type}:${String(entityId)}`
}

export function isStaleEvent(event: DigitalTwinEvent, state: EventDedupState): boolean {
  if (state.seenIds.includes(event.data.eventId)) return true
  return event.data.timestamp < (state.lastTimestamps[eventScopeKey(event)] ?? 0)
}

export function nextDedupState(event: DigitalTwinEvent, state: EventDedupState): EventDedupState {
  const key = eventScopeKey(event)
  return {
    lastTimestamps: {
      ...state.lastTimestamps,
      [key]: Math.max(state.lastTimestamps[key] ?? 0, event.data.timestamp),
    },
    seenIds: [event.data.eventId, ...state.seenIds].slice(0, 200),
  }
}

function eventDate(timestamp: number): string {
  return new Date(timestamp).toISOString()
}

export function applyDeviceRegistered(
  event: DigitalTwinEvent,
  devices: DigitalTwinDevice[],
): DigitalTwinDevice[] {
  const data = event.data as Record<string, any>
  const device: DigitalTwinDevice = {
    id: data.id ?? 0,
    deviceCode: data.deviceCode,
    deviceName: data.deviceName ?? '',
    deviceType: data.deviceType ?? '',
    workshopId: data.workshopId ?? '',
    productionLineId: data.productionLineId ?? '',
    status: data.status ?? 'OFFLINE',
    positionX: data.positionX ?? 0,
    positionY: data.positionY ?? 0,
    positionZ: data.positionZ ?? 0,
    rotation: data.rotation ?? 0,
    efficiency: data.efficiency ?? 0,
    lastHeartbeat: data.lastHeartbeat ?? '',
    source: data.source === 'DEMO' ? 'DEMO' : 'REAL',
    createdAt: data.createdAt ?? eventDate(event.data.timestamp),
    updatedAt: data.updatedAt ?? eventDate(event.data.timestamp),
  }
  const index = devices.findIndex((item) => item.deviceCode === device.deviceCode)
  if (index < 0) return [device, ...devices]
  return devices.map((item, current) => current === index ? device : item)
}

export function applyDeviceStatusChanged(
  event: DigitalTwinEvent,
  devices: DigitalTwinDevice[],
): DigitalTwinDevice[] {
  const data = event.data as Record<string, any>
  return devices.map((device) => device.deviceCode === data.deviceCode
    ? { ...device, status: data.status, updatedAt: eventDate(event.data.timestamp) }
    : device)
}

export function applyDevicePositionUpdated(
  event: DigitalTwinEvent,
  devices: DigitalTwinDevice[],
): DigitalTwinDevice[] {
  const data = event.data as Record<string, any>
  const position = data.position ?? {}
  return devices.map((device) => device.deviceCode === data.deviceCode
    ? {
        ...device,
        positionX: data.positionX ?? position.x ?? device.positionX,
        positionY: data.positionY ?? position.y ?? device.positionY,
        positionZ: data.positionZ ?? position.z ?? device.positionZ,
        rotation: data.rotation ?? device.rotation,
        updatedAt: eventDate(event.data.timestamp),
      }
    : device)
}

export function applyAgvPositionUpdated(
  event: DigitalTwinEvent,
  devices: DigitalTwinDevice[],
): DigitalTwinDevice[] {
  const data = event.data as Record<string, any>
  const deviceCode = data.deviceCode ?? data.agvCode
  const position = data.position ?? {}
  return devices.map((device) => device.deviceCode === deviceCode
    ? {
        ...device,
        positionX: data.positionX ?? data.x ?? position.x ?? device.positionX,
        positionY: data.positionY ?? data.y ?? position.y ?? device.positionY,
        positionZ: data.positionZ ?? data.z ?? position.z ?? device.positionZ,
        rotation: data.rotation ?? device.rotation,
        updatedAt: eventDate(event.data.timestamp),
      }
    : device)
}

export function applyWorkshopCreated(
  event: DigitalTwinEvent,
  workshops: Workshop[],
): Workshop[] {
  const data = event.data as Record<string, any>
  const workshop: Workshop = {
    id: data.id ?? 0,
    workshopCode: data.workshopCode,
    workshopName: data.workshopName ?? '',
    description: data.description ?? '',
    status: data.status,
    area: data.area,
    location: data.location,
    centerX: data.centerX,
    centerY: data.centerY,
    width: data.width,
    length: data.length,
    createdAt: data.createdAt ?? eventDate(event.data.timestamp),
    updatedAt: data.updatedAt ?? eventDate(event.data.timestamp),
  }
  const index = workshops.findIndex((item) => item.workshopCode === workshop.workshopCode)
  if (index < 0) return [workshop, ...workshops]
  return workshops.map((item, current) => current === index ? workshop : item)
}

export function applyProductionLineCreated(
  event: DigitalTwinEvent,
  lines: ProductionLine[],
): ProductionLine[] {
  const data = event.data as Record<string, any>
  const line: ProductionLine = {
    id: data.id ?? 0,
    lineCode: data.lineCode,
    lineName: data.lineName ?? '',
    workshopId: data.workshopId ?? '',
    status: data.status,
    capacity: data.capacity ?? 0,
    currentOutput: data.currentOutput ?? 0,
    efficiency: data.efficiency ?? 0,
    productTypes: data.productTypes,
    createdAt: data.createdAt ?? eventDate(event.data.timestamp),
    updatedAt: data.updatedAt ?? eventDate(event.data.timestamp),
  }
  const index = lines.findIndex((item) => item.lineCode === line.lineCode)
  if (index < 0) return [line, ...lines]
  return lines.map((item, current) => current === index ? line : item)
}

export function applyAlertCreated(event: DigitalTwinEvent, alerts: Alert[]): Alert[] {
  const data = event.data as Record<string, any>
  const alert: Alert = {
    id: data.alertId ?? data.id,
    alertCode: data.alertCode,
    deviceCode: data.deviceCode ?? '',
    workshopId: data.workshopId ?? '',
    level: data.level ?? 'INFO',
    type: data.type ?? 'OTHER',
    title: data.title ?? '',
    description: data.description ?? '',
    status: data.status ?? 'TRIGGERED',
    solution: data.solution ?? '',
    acknowledgedBy: data.acknowledgedBy ?? '',
    resolvedBy: data.resolvedBy ?? '',
    occurredAt: data.occurredAt ?? eventDate(event.data.timestamp),
    acknowledgedAt: data.acknowledgedAt ?? '',
    resolvedAt: data.resolvedAt ?? '',
    createdAt: data.createdAt ?? eventDate(event.data.timestamp),
  }
  const index = alerts.findIndex((item) => item.alertCode === alert.alertCode)
  if (index < 0) return [alert, ...alerts]
  return alerts.map((item, current) => current === index ? alert : item)
}

export function applyAlertAcknowledged(event: DigitalTwinEvent, alerts: Alert[]): Alert[] {
  const data = event.data as Record<string, any>
  return alerts.map((alert) => alert.id === (data.alertId ?? data.id)
    ? {
        ...alert,
        status: data.status ?? 'ACKNOWLEDGED',
        acknowledgedBy: data.acknowledgedBy ?? alert.acknowledgedBy,
        acknowledgedAt: data.acknowledgedAt ?? eventDate(event.data.timestamp),
      }
    : alert)
}

export function applyAlertResolved(event: DigitalTwinEvent, alerts: Alert[]): Alert[] {
  const data = event.data as Record<string, any>
  return alerts.map((alert) => alert.id === (data.alertId ?? data.id)
    ? {
        ...alert,
        status: data.status ?? 'RESOLVED',
        solution: data.solution ?? alert.solution,
        resolvedBy: data.resolvedBy ?? alert.resolvedBy,
        resolvedAt: data.resolvedAt ?? eventDate(event.data.timestamp),
      }
    : alert)
}

export interface ProductionOutputData {
  lineCode: string
  output: number
  stats: StatsSummary
}

export function applyProductionOutput(
  event: DigitalTwinEvent<ProductionOutputData>,
  stats: StatsSummary,
): StatsSummary {
  return event.data.stats ?? stats
}
