import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import { createResourceStatusOptions, createResourceTypeOptions, formatScheduleDate as formatDate, formatScheduleDateTime as formatDateTime, getOperationStatusType as getOpStatusType, getResourceStatusType, getSchedulePriorityType as getPriorityType, getScheduleStatusType as getStatusType } from './scheduling.helpers'
import { useScheduleOrders } from './useSchedulingOrders'
import { useScheduleResources } from './useSchedulingResources'

export function useScheduling() {
  const { t } = useI18n()
  const router = useRouter()
  const disposed = ref(false)
  const activeTab = ref('orders')
  const resources = useScheduleResources(t, disposed)
  const orders = useScheduleOrders(t, router, disposed, resources.loadResources)
  const resourceTypeOptions = computed(() => createResourceTypeOptions(t))
  const resourceStatusOptions = computed(() => createResourceStatusOptions(t))
  onMounted(() => {
    void orders.getList()
    void orders.loadOverdue()
    void resources.loadResources()
  })
  onBeforeUnmount(() => { disposed.value = true })
  return { activeTab, ...orders, ...resources, resourceTypeOptions, resourceStatusOptions, getStatusType, getPriorityType, getOpStatusType, getResourceStatusType, formatDateTime, formatDate }
}
