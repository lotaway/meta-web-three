<script setup lang="ts">
import { ref, onMounted, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Refresh, Plus } from '@element-plus/icons-vue'
import {
  listOrdersAPI, createOrderAPI, scheduleOrderAPI,
  startProductionAPI, pauseProductionAPI, resumeProductionAPI,
  completeProductionAPI, cancelOrderAPI,
  listStationsAPI, createStationAPI, assignOrderToStationAPI,
  getStationBindingsAPI, bindEquipmentAPI, bindToolAPI, bindPersonnelAPI,
  unbindStationAPI,
  type ProductionOrder, type WorkStation, type WorkStationBinding,
} from '@/apis/production'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const activeTab = ref('orders')
const ordersLoading = ref(false)
const stationsLoading = ref(false)
const bindingsLoading = ref(false)

const orders = ref<ProductionOrder[]>([])
const stations = ref<WorkStation[]>([])
const bindings = ref<WorkStationBinding[]>([])
const selectedStationForBindings = ref('')

const orderDialog = ref(false)
const orderForm = ref<Pick<ProductionOrder, 'productCode' | 'productName' | 'priority' | 'workshopCode'> & { quantity: number }>({ productCode: '', productName: '', quantity: 10, priority: 'NORMAL', workshopCode: '' })
const stationDialog = ref(false)
const stationForm = ref({ stationCode: '', stationName: '', stationType: 'ASSEMBLY', workshopCode: '', capacity: 10 })
const assignDialog = ref(false)
const assignStationCode = ref('')
const assignOrderCode = ref('')
const bindDialog = ref(false)
const bindForm = ref({ workstationCode: '', bindingType: 'EQUIPMENT', targetCode: '', targetName: '', targetType: '' })

const statusLabels = computed<Record<string, string>>(() => ({
  PENDING: t('production.statuses.pending'),
  SCHEDULED: t('production.statuses.scheduled'),
  IN_PROGRESS: t('production.statuses.inProgress'),
  PAUSED: t('production.statuses.paused'),
  COMPLETED: t('production.statuses.completed'),
  CANCELLED: t('production.statuses.cancelled'),
  IDLE: t('production.statuses.idle'),
  OPERATING: t('production.statuses.operating'),
  MAINTENANCE: t('production.statuses.maintenance'),
  BREAKDOWN: t('production.statuses.breakdown'),
  OFFLINE: t('production.statuses.offline'),
  ACTIVE: t('production.statuses.active')
}))

const priorityLabels = computed<Record<string, string>>(() => ({
  LOW: t('production.priorities.low'),
  NORMAL: t('production.priorities.normal'),
  HIGH: t('production.priorities.high'),
  URGENT: t('production.priorities.urgent')
}))

const stationTypeLabels = computed<Record<string, string>>(() => ({
  ASSEMBLY: t('production.stationTypes.assembly'),
  MACHINING: t('production.stationTypes.machining'),
  INSPECTION: t('production.stationTypes.inspection'),
  PACKAGING: t('production.stationTypes.packaging')
}))

const bindingTypeLabels = computed<Record<string, string>>(() => ({
  EQUIPMENT: t('production.bindingTypes.equipment'),
  TOOL: t('production.bindingTypes.tool'),
  PERSONNEL: t('production.bindingTypes.personnel')
}))

const getStatusLabel = (status?: string) => statusLabels.value[status || ''] || status || '-'
const getPriorityLabel = (priority?: string) => priorityLabels.value[priority || ''] || priority || '-'
const getStationTypeLabel = (type?: string) => stationTypeLabels.value[type || ''] || type || '-'
const getBindingTypeLabel = (type?: string) => bindingTypeLabels.value[type || ''] || type || '-'

const loadOrders = async () => {
  ordersLoading.value = true
  try {
    const res = await listOrdersAPI()
    orders.value = res.data || []
  } catch (error) {
    console.error('Failed to load production orders', error)
    ElMessage.error(t('production.loadOrdersFailed'))
  } finally {
    ordersLoading.value = false
  }
}

const loadStations = async () => {
  stationsLoading.value = true
  try {
    const res = await listStationsAPI()
    stations.value = res.data || []
  } catch (error) {
    console.error('Failed to load work stations', error)
    ElMessage.error(t('production.loadStationsFailed'))
  } finally {
    stationsLoading.value = false
  }
}

const loadBindings = async (code: string) => {
  selectedStationForBindings.value = code
  if (!code) {
    bindings.value = []
    return
  }
  bindingsLoading.value = true
  try {
    const res = await getStationBindingsAPI(code)
    bindings.value = res.data || []
  } catch (error) {
    console.error('Failed to load station bindings', error)
    ElMessage.error(t('production.loadBindingsFailed'))
  } finally {
    bindingsLoading.value = false
  }
}

const createOrder = async () => {
  try {
    await createOrderAPI({
      productCode: orderForm.value.productCode,
      productName: orderForm.value.productName,
      quantityPlanned: orderForm.value.quantity,
      priority: orderForm.value.priority,
      workshopCode: orderForm.value.workshopCode
    })
    ElMessage.success(t('production.createOrderSuccess'))
    orderDialog.value = false
    await loadOrders()
  } catch (error) {
    console.error('Failed to create production order', error)
    ElMessage.error(t('production.createOrderFailed'))
  }
}

const openSchedule = async (order: ProductionOrder) => {
  try {
    const { value } = await ElMessageBox.prompt(
      t('production.enterProductionLineCode'),
      t('production.scheduleOrderTitle'),
      { inputPlaceholder: t('production.productionLineCode') }
    )
    if (!value) return
    await scheduleOrderAPI(order.id, value)
    ElMessage.success(t('production.scheduleSuccess'))
    await loadOrders()
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to schedule production order', error)
    ElMessage.error(t('production.scheduleFailed'))
  }
}

const reportProductionLifecycleFailure = (error: unknown) => {
  console.error('Failed to update production order', error)
  ElMessage.error(t('production.operationFailed'))
}

const lifecycleAction = async (
  id: number,
  actionKey: string,
  fn: (id: number) => Promise<ProductionOrder>
) => {
  const action = t(actionKey)
  try {
    await ElMessageBox.confirm(t('production.confirmAction', { action }), t('common.confirm'), { type: 'warning' })
    await fn(id)
    ElMessage.success(t('production.actionSuccess', { action }))
    await loadOrders()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') reportProductionLifecycleFailure(error)
  }
}

const createStation = async () => {
  try {
    await createStationAPI(stationForm.value)
    ElMessage.success(t('production.createStationSuccess'))
    stationDialog.value = false
    await loadStations()
  } catch (error) {
    console.error('Failed to create work station', error)
    ElMessage.error(t('production.createStationFailed'))
  }
}

const assignStation = async () => {
  try {
    await assignOrderToStationAPI(assignStationCode.value, assignOrderCode.value)
    ElMessage.success(t('production.assignSuccess'))
    assignDialog.value = false
    await loadStations()
  } catch (error) {
    console.error('Failed to assign production order', error)
    ElMessage.error(t('production.assignFailed'))
  }
}

const createBinding = async () => {
  try {
    const { workstationCode, bindingType, targetCode, targetName, targetType } = bindForm.value
    if (bindingType === 'EQUIPMENT') await bindEquipmentAPI(workstationCode, targetCode, targetName, targetType)
    else if (bindingType === 'TOOL') await bindToolAPI(workstationCode, targetCode, targetName, targetType)
    else await bindPersonnelAPI(workstationCode, targetCode, targetName, targetType)
    ElMessage.success(t('production.bindSuccess'))
    bindDialog.value = false
    await loadBindings(workstationCode)
  } catch (error) {
    console.error('Failed to bind station resource', error)
    ElMessage.error(t('production.bindFailed'))
  }
}

const unbind = async (id: number) => {
  try {
    await ElMessageBox.confirm(t('production.confirmUnbind'), t('common.confirm'))
    await unbindStationAPI(id)
    ElMessage.success(t('production.unbindSuccess'))
    await loadBindings(selectedStationForBindings.value)
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to unbind station resource', error)
    ElMessage.error(t('production.unbindFailed'))
  }
}

const refreshAll = () => {
  void Promise.all([loadOrders(), loadStations()])
}

const statusTag = (status?: string): 'success' | 'warning' | 'danger' | 'info' => {
  const types: Record<string, 'success' | 'warning' | 'danger' | 'info'> = {
    PENDING: 'info',
    SCHEDULED: 'warning',
    IN_PROGRESS: 'success',
    PAUSED: 'warning',
    COMPLETED: 'success',
    CANCELLED: 'danger',
    IDLE: 'info',
    OPERATING: 'success',
    MAINTENANCE: 'warning',
    BREAKDOWN: 'danger',
    OFFLINE: 'danger'
  }
  return types[status || ''] || 'info'
}

onMounted(refreshAll)
</script>

<template>
  <div class="pm-container">
    <div class="toolbar">
      <el-button :icon="Refresh" @click="refreshAll">{{ t('production.refresh') }}</el-button>
    </div>

    <el-tabs v-model="activeTab" type="border-card">

      <el-tab-pane :label="t('production.productionOrders')" name="orders">
        <div class="section-toolbar">
          <el-button type="primary" :icon="Plus" @click="orderDialog = true">{{ t('production.createOrder') }}</el-button>
        </div>
        <el-table :data="orders" border stripe v-loading="ordersLoading">
          <el-table-column prop="orderCode" :label="t('production.code')" width="130" />
          <el-table-column prop="productName" :label="t('production.product')" min-width="150" />
          <el-table-column prop="quantityPlanned" :label="t('production.quantity')" width="60" />
          <el-table-column prop="priority" :label="t('production.priority')" width="80">
            <template #default="{ row }"><el-tag :type="row.priority === 'URGENT' ? 'danger' : row.priority === 'HIGH' ? 'warning' : 'info'" size="small">{{ getPriorityLabel(row.priority) }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="progressPercentage" :label="t('production.progress')" width="120">
            <template #default="{ row }">
              <el-progress :percentage="Math.round(row.progressPercentage || 0)" :status="row.status === 'COMPLETED' ? 'success' : undefined" />
            </template>
          </el-table-column>
          <el-table-column prop="status" :label="t('production.status')" width="110">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ getStatusLabel(row.status) }}</el-tag></template>
          </el-table-column>
          <el-table-column :label="t('production.operationColumn')" width="360" fixed="right">
            <template #default="{ row }">
              <el-button v-if="row.status === 'PENDING'" link type="primary" size="small" @click="openSchedule(row as ProductionOrder)">{{ t('production.actions.schedule') }}</el-button>
              <el-button v-if="row.status === 'SCHEDULED'" link type="success" size="small" @click="lifecycleAction(row.id, 'production.actions.start', startProductionAPI)">{{ t('production.actions.start') }}</el-button>
              <el-button v-if="row.status === 'IN_PROGRESS'" link type="warning" size="small" @click="lifecycleAction(row.id, 'production.actions.pause', pauseProductionAPI)">{{ t('production.actions.pause') }}</el-button>
              <el-button v-if="row.status === 'PAUSED'" link type="success" size="small" @click="lifecycleAction(row.id, 'production.actions.resume', resumeProductionAPI)">{{ t('production.actions.resume') }}</el-button>
              <el-button v-if="row.status === 'IN_PROGRESS'" link type="success" size="small" @click="lifecycleAction(row.id, 'production.actions.complete', completeProductionAPI)">{{ t('production.actions.complete') }}</el-button>
              <el-button v-if="!['COMPLETED', 'CANCELLED'].includes(row.status)" link type="danger" size="small" @click="lifecycleAction(row.id, 'production.actions.cancel', cancelOrderAPI)">{{ t('production.actions.cancel') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('production.workStations')" name="stations">
        <div class="section-toolbar">
          <el-button type="primary" :icon="Plus" @click="stationDialog = true">{{ t('production.createStation') }}</el-button>
          <el-button @click="assignDialog = true">{{ t('production.assignOrder') }}</el-button>
        </div>
        <el-table :data="stations" border stripe v-loading="stationsLoading">
          <el-table-column prop="stationCode" :label="t('production.code')" width="110" />
          <el-table-column prop="stationName" :label="t('production.name')" min-width="140" />
          <el-table-column prop="stationType" :label="t('production.type')" width="100"><template #default="{ row }">{{ getStationTypeLabel(row.stationType) }}</template></el-table-column>
          <el-table-column prop="workshopCode" :label="t('production.workshop')" width="100" />
          <el-table-column prop="capacity" :label="t('production.capacity')" width="70" />
          <el-table-column prop="currentLoad" :label="t('production.load')" width="60" />
          <el-table-column prop="currentOrderCode" :label="t('production.currentOrder')" min-width="130" />
          <el-table-column prop="status" :label="t('production.status')" width="110">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ getStatusLabel(row.status) }}</el-tag></template>
          </el-table-column>
          <el-table-column :label="t('production.operationColumn')" width="120">
            <template #default="{ row }">
              <el-button link type="primary" size="small" @click="loadBindings(row.stationCode); activeTab = 'bindings'">{{ t('production.bindings') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('production.stationBindings')" name="bindings">
        <div class="section-toolbar">
          <el-select v-model="selectedStationForBindings" :placeholder="t('production.selectStation')" @change="loadBindings" class="production-filter">
            <el-option v-for="s in stations" :key="s.stationCode" :label="s.stationName" :value="s.stationCode" />
          </el-select>
          <el-button v-if="selectedStationForBindings" type="primary" :icon="Plus" @click="bindForm.workstationCode = selectedStationForBindings; bindDialog = true">{{ t('production.bind') }}</el-button>
        </div>
        <el-table :data="bindings" border stripe v-loading="bindingsLoading">
          <el-table-column prop="bindingType" :label="t('production.type')" width="100">
            <template #default="{ row }"><el-tag>{{ getBindingTypeLabel(row.bindingType) }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="targetCode" :label="t('production.code')" width="120" />
          <el-table-column prop="targetName" :label="t('production.name')" min-width="150" />
          <el-table-column prop="targetType" :label="t('production.targetType')" width="110" />
          <el-table-column prop="isPrimary" :label="t('production.primary')" width="70">
            <template #default="{ row }"><el-tag :type="row.isPrimary ? 'success' : 'info'" size="small">{{ row.isPrimary ? t('production.yes') : t('production.no') }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="status" :label="t('production.status')" width="80">
            <template #default="{ row }"><el-tag :type="row.status === 'ACTIVE' ? 'success' : 'info'" size="small">{{ getStatusLabel(row.status) }}</el-tag></template>
          </el-table-column>
          <el-table-column :label="t('production.operationColumn')" width="100">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="unbind(row.id)">{{ t('production.unbind') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>
    </el-tabs>

    <el-dialog class="responsive-dialog" v-model="orderDialog" :title="t('production.createOrder')" width="min(640px, calc(100vw - 32px))">
      <el-form :model="orderForm" label-width="120px">
        <el-form-item :label="t('production.productCode')"><el-input v-model="orderForm.productCode" /></el-form-item>
        <el-form-item :label="t('production.productName')"><el-input v-model="orderForm.productName" /></el-form-item>
        <el-form-item :label="t('production.quantity')"><el-input-number v-model="orderForm.quantity" :min="1" style="width:100%" /></el-form-item>
        <el-form-item :label="t('production.priority')">
          <el-select v-model="orderForm.priority" style="width:100%">
            <el-option :label="t('production.priorities.low')" value="LOW" /><el-option :label="t('production.priorities.normal')" value="NORMAL" />
            <el-option :label="t('production.priorities.high')" value="HIGH" /><el-option :label="t('production.priorities.urgent')" value="URGENT" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('production.workshop')"><el-input v-model="orderForm.workshopCode" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="orderDialog = false">{{ t('production.actions.cancel') }}</el-button>
        <el-button type="primary" @click="createOrder">{{ t('production.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="stationDialog" :title="t('production.createStation')" width="min(450px, calc(100vw - 32px))">
      <el-form :model="stationForm" label-width="120px">
        <el-form-item :label="t('production.stationCode')"><el-input v-model="stationForm.stationCode" /></el-form-item>
        <el-form-item :label="t('production.stationName')"><el-input v-model="stationForm.stationName" /></el-form-item>
        <el-form-item :label="t('production.type')">
          <el-select v-model="stationForm.stationType" style="width:100%">
            <el-option :label="t('production.stationTypes.assembly')" value="ASSEMBLY" /><el-option :label="t('production.stationTypes.machining')" value="MACHINING" />
            <el-option :label="t('production.stationTypes.inspection')" value="INSPECTION" /><el-option :label="t('production.stationTypes.packaging')" value="PACKAGING" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('production.workshop')"><el-input v-model="stationForm.workshopCode" /></el-form-item>
        <el-form-item :label="t('production.capacity')"><el-input-number v-model="stationForm.capacity" :min="1" style="width:100%" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="stationDialog = false">{{ t('production.actions.cancel') }}</el-button>
        <el-button type="primary" @click="createStation">{{ t('production.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="assignDialog" :title="t('production.assignOrder')" width="min(400px, calc(100vw - 32px))">
      <el-form label-width="130px">
        <el-form-item :label="t('production.stationCode')"><el-input v-model="assignStationCode" /></el-form-item>
        <el-form-item :label="t('production.orderCode')"><el-input v-model="assignOrderCode" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="assignDialog = false">{{ t('production.actions.cancel') }}</el-button>
        <el-button type="primary" @click="assignStation">{{ t('production.assign') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog class="responsive-dialog" v-model="bindDialog" :title="t('production.createBinding')" width="min(450px, calc(100vw - 32px))">
      <el-form :model="bindForm" label-width="130px">
        <el-form-item :label="t('production.bindingType')">
          <el-select v-model="bindForm.bindingType" style="width:100%">
            <el-option :label="t('production.bindingTypes.equipment')" value="EQUIPMENT" /><el-option :label="t('production.bindingTypes.tool')" value="TOOL" />
            <el-option :label="t('production.bindingTypes.personnel')" value="PERSONNEL" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('production.targetCode')"><el-input v-model="bindForm.targetCode" /></el-form-item>
        <el-form-item :label="t('production.targetName')"><el-input v-model="bindForm.targetName" /></el-form-item>
        <el-form-item :label="t('production.targetType')"><el-input v-model="bindForm.targetType" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="bindDialog = false">{{ t('production.actions.cancel') }}</el-button>
        <el-button type="primary" @click="createBinding">{{ t('production.bind') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.pm-container { padding: 20px; }
.toolbar { margin-bottom: 16px; }

.production-toolbar {
  margin-bottom: 20px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.production-filter {
  width: 200px;
  max-width: 100%;
}
@media (max-width: 768px) {
  .production-toolbar {
    align-items: stretch;
  }

  .production-filter {
    width: 100%;
  }
}
@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>
