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
const orderForm = ref({ productCode: '', productName: '', quantity: 10, priority: 'NORMAL', workshopCode: '' })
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
    orders.value = (res.data as ProductionOrder[]) || []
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
    stations.value = (res.data as WorkStation[]) || []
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
    bindings.value = (res.data as WorkStationBinding[]) || []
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
      priority: orderForm.value.priority as any,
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

const lifecycleAction = async (
  id: number,
  actionKey: string,
  fn: (id: number) => Promise<any>
) => {
  const action = t(actionKey)
  try {
    await ElMessageBox.confirm(
      t('production.confirmAction', { action }),
      t('common.confirm'),
      { type: 'warning' }
    )
    await fn(id)
    ElMessage.success(t('production.actionSuccess', { action }))
    await loadOrders()
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to update production order', error)
    ElMessage.error(t('production.operationFailed'))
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
      <el-button :icon="Refresh" @click="refreshAll">Refresh</el-button>
    </div>

    <el-tabs v-model="activeTab" type="border-card">

      <el-tab-pane label="Production Orders" name="orders">
        <div class="section-toolbar">
          <el-button type="primary" :icon="Plus" @click="orderDialog = true">Create Order</el-button>
        </div>
        <el-table :data="orders" border stripe v-loading="loading">
          <el-table-column prop="orderCode" label="Code" width="130" />
          <el-table-column prop="productName" label="Product" min-width="150" />
          <el-table-column prop="quantityPlanned" label="Qty" width="60" />
          <el-table-column prop="priority" label="Priority" width="80">
            <template #default="{ row }"><el-tag :type="row.priority === 'URGENT' ? 'danger' : row.priority === 'HIGH' ? 'warning' : 'info'" size="small">{{ row.priority }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="progressPercentage" label="Progress" width="120">
            <template #default="{ row }">
              <el-progress :percentage="Math.round(row.progressPercentage || 0)" :status="row.status === 'COMPLETED' ? 'success' : undefined" />
            </template>
          </el-table-column>
          <el-table-column prop="status" label="Status" width="110">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ row.status }}</el-tag></template>
          </el-table-column>
          <el-table-column label="Actions" width="360" fixed="right">
            <template #default="{ row }">
              <el-button v-if="row.status === 'PENDING'" link type="primary" size="small" @click="openSchedule(row as ProductionOrder)">Schedule</el-button>
              <el-button v-if="row.status === 'SCHEDULED'" link type="success" size="small" @click="lifecycleAction(row.id, 'Start', startProductionAPI)">Start</el-button>
              <el-button v-if="row.status === 'IN_PROGRESS'" link type="warning" size="small" @click="lifecycleAction(row.id, 'Pause', pauseProductionAPI)">Pause</el-button>
              <el-button v-if="row.status === 'PAUSED'" link type="success" size="small" @click="lifecycleAction(row.id, 'Resume', resumeProductionAPI)">Resume</el-button>
              <el-button v-if="row.status === 'IN_PROGRESS'" link type="success" size="small" @click="lifecycleAction(row.id, 'Complete', completeProductionAPI)">Complete</el-button>
              <el-button v-if="!['COMPLETED', 'CANCELLED'].includes(row.status)" link type="danger" size="small" @click="lifecycleAction(row.id, 'Cancel', cancelOrderAPI)">Cancel</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane label="Work Stations" name="stations">
        <div class="section-toolbar">
          <el-button type="primary" :icon="Plus" @click="stationDialog = true">Create Station</el-button>
          <el-button @click="assignDialog = true">Assign Order</el-button>
        </div>
        <el-table :data="stations" border stripe v-loading="loading">
          <el-table-column prop="stationCode" label="Code" width="110" />
          <el-table-column prop="stationName" label="Name" min-width="140" />
          <el-table-column prop="stationType" label="Type" width="100" />
          <el-table-column prop="workshopCode" label="Workshop" width="100" />
          <el-table-column prop="capacity" label="Capacity" width="70" />
          <el-table-column prop="currentLoad" label="Load" width="60" />
          <el-table-column prop="currentOrderCode" label="Current Order" min-width="130" />
          <el-table-column prop="status" label="Status" width="110">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ row.status }}</el-tag></template>
          </el-table-column>
          <el-table-column label="Actions" width="120">
            <template #default="{ row }">
              <el-button link type="primary" size="small" @click="loadBindings(row.stationCode); activeTab = 'bindings'">Bindings</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane label="Station Bindings" name="bindings">
        <div class="section-toolbar">
          <el-select v-model="selectedStationForBindings" placeholder="Select station" @change="loadBindings" style="width:200px; margin-right:8px">
            <el-option v-for="s in stations" :key="s.stationCode" :label="s.stationName" :value="s.stationCode" />
          </el-select>
          <el-button v-if="selectedStationForBindings" type="primary" :icon="Plus" @click="bindForm.workstationCode = selectedStationForBindings; bindDialog = true">Bind</el-button>
        </div>
        <el-table :data="bindings" border stripe>
          <el-table-column prop="bindingType" label="Type" width="100">
            <template #default="{ row }"><el-tag>{{ row.bindingType }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="targetCode" label="Code" width="120" />
          <el-table-column prop="targetName" label="Name" min-width="150" />
          <el-table-column prop="targetType" label="Target Type" width="110" />
          <el-table-column prop="isPrimary" label="Primary" width="70">
            <template #default="{ row }"><el-tag :type="row.isPrimary ? 'success' : 'info'" size="small">{{ row.isPrimary ? 'Yes' : 'No' }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="status" label="Status" width="80">
            <template #default="{ row }"><el-tag :type="row.status === 'ACTIVE' ? 'success' : 'info'" size="small">{{ row.status }}</el-tag></template>
          </el-table-column>
          <el-table-column label="Actions" width="100">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="unbind(row.id)">Unbind</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="orderDialog" title="Create Order" width="450px">
      <el-form :model="orderForm" label-width="120px">
        <el-form-item label="Product Code"><el-input v-model="orderForm.productCode" /></el-form-item>
        <el-form-item label="Product Name"><el-input v-model="orderForm.productName" /></el-form-item>
        <el-form-item label="Quantity"><el-input-number v-model="orderForm.quantity" :min="1" style="width:100%" /></el-form-item>
        <el-form-item label="Priority">
          <el-select v-model="orderForm.priority" style="width:100%">
            <el-option label="Low" value="LOW" /><el-option label="Normal" value="NORMAL" />
            <el-option label="High" value="HIGH" /><el-option label="Urgent" value="URGENT" />
          </el-select>
        </el-form-item>
        <el-form-item label="Workshop"><el-input v-model="orderForm.workshopCode" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="orderDialog = false">Cancel</el-button>
        <el-button type="primary" @click="createOrder">Create</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="stationDialog" title="Create Station" width="450px">
      <el-form :model="stationForm" label-width="120px">
        <el-form-item label="Station Code"><el-input v-model="stationForm.stationCode" /></el-form-item>
        <el-form-item label="Station Name"><el-input v-model="stationForm.stationName" /></el-form-item>
        <el-form-item label="Type">
          <el-select v-model="stationForm.stationType" style="width:100%">
            <el-option label="Assembly" value="ASSEMBLY" /><el-option label="Machining" value="MACHINING" />
            <el-option label="Inspection" value="INSPECTION" /><el-option label="Packaging" value="PACKAGING" />
          </el-select>
        </el-form-item>
        <el-form-item label="Workshop"><el-input v-model="stationForm.workshopCode" /></el-form-item>
        <el-form-item label="Capacity"><el-input-number v-model="stationForm.capacity" :min="1" style="width:100%" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="stationDialog = false">Cancel</el-button>
        <el-button type="primary" @click="createStation">Create</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="assignDialog" title="Assign Order to Station" width="400px">
      <el-form label-width="130px">
        <el-form-item label="Station Code"><el-input v-model="assignStationCode" /></el-form-item>
        <el-form-item label="Order Code"><el-input v-model="assignOrderCode" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="assignDialog = false">Cancel</el-button>
        <el-button type="primary" @click="assignStation">Assign</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="bindDialog" title="Create Binding" width="450px">
      <el-form :model="bindForm" label-width="130px">
        <el-form-item label="Binding Type">
          <el-select v-model="bindForm.bindingType" style="width:100%">
            <el-option label="Equipment" value="EQUIPMENT" /><el-option label="Tool" value="TOOL" />
            <el-option label="Personnel" value="PERSONNEL" />
          </el-select>
        </el-form-item>
        <el-form-item label="Target Code"><el-input v-model="bindForm.targetCode" /></el-form-item>
        <el-form-item label="Target Name"><el-input v-model="bindForm.targetName" /></el-form-item>
        <el-form-item label="Target Type"><el-input v-model="bindForm.targetType" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="bindDialog = false">Cancel</el-button>
        <el-button type="primary" @click="createBinding">Bind</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.pm-container { padding: 20px; }
.toolbar { margin-bottom: 16px; }
.section-toolbar { margin-bottom: 12px; }
</style>
