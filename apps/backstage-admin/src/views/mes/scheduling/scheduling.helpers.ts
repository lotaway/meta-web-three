import type { ResourceStatus, ResourceType } from '@/apis/scheduling'

type Translate = (key: string) => string
type TagType = 'primary' | 'success' | 'warning' | 'info' | 'danger'

export function getScheduleStatusType(status: string): TagType {
  const types: Record<string, TagType> = {
    PENDING: 'info',
    SCHEDULED: 'primary',
    IN_PROGRESS: 'warning',
    COMPLETED: 'success',
    DELAYED: 'danger',
    CANCELLED: 'info'
  }
  return types[status] ?? 'info'
}

export function getSchedulePriorityType(priority: string): TagType {
  const types: Record<string, TagType> = {
    LOW: 'info',
    NORMAL: 'primary',
    HIGH: 'warning',
    URGENT: 'danger'
  }
  return types[priority] ?? 'info'
}

export function getOperationStatusType(status: string): TagType {
  const types: Record<string, TagType> = {
    PENDING: 'info',
    SCHEDULED: 'primary',
    IN_PROGRESS: 'warning',
    COMPLETED: 'success',
    BLOCKED: 'danger'
  }
  return types[status] ?? 'info'
}

export function getResourceStatusType(status: string): Exclude<TagType, 'primary'> {
  const types: Record<string, Exclude<TagType, 'primary'>> = {
    AVAILABLE: 'success',
    OCCUPIED: 'warning',
    MAINTENANCE: 'info',
    OFFLINE: 'danger'
  }
  return types[status] ?? 'info'
}

export function createResourceTypeOptions(t: Translate): Array<{ value: ResourceType; label: string }> {
  return [
    { value: 'EQUIPMENT', label: t('mes.scheduling.resourceTypeEQUIPMENT') },
    { value: 'WORK_CENTER', label: t('mes.scheduling.resourceTypeWORK_CENTER') },
    { value: 'LABOR', label: t('mes.scheduling.resourceTypeLABOR') },
    { value: 'TOOL', label: t('mes.scheduling.resourceTypeTOOL') }
  ]
}

export function createResourceStatusOptions(t: Translate): Array<{ value: ResourceStatus; label: string }> {
  return [
    { value: 'AVAILABLE', label: t('mes.scheduling.resourceStatusAVAILABLE') },
    { value: 'OCCUPIED', label: t('mes.scheduling.resourceStatusOCCUPIED') },
    { value: 'MAINTENANCE', label: t('mes.scheduling.resourceStatusMAINTENANCE') },
    { value: 'OFFLINE', label: t('mes.scheduling.resourceStatusOFFLINE') }
  ]
}

export function formatScheduleDateTime(dateString: string) {
  if (!dateString) return '-'
  return new Date(dateString).toLocaleString()
}

export function formatScheduleDate(dateString: string) {
  if (!dateString) return '-'
  return new Date(dateString).toLocaleDateString()
}
