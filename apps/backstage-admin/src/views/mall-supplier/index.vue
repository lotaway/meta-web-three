<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Plus, View } from '@element-plus/icons-vue'
import {
  getMallSupplierListAPI,
  getMallSupplierByIdAPI,
  registerMallSupplierAPI,
  submitMallSupplierVerificationAPI,
  verifyMallSupplierAPI,
  getMallSupplierPerformanceAPI,
  updateMallSupplierScoreAPI,
  type MallSupplier,
  type MallSupplierRegistration
} from '@/apis/mallSupplier'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()
const list = ref<MallSupplier[]>([])
const listLoading = ref(true)
const dialogVisible = ref(false)
const dialogLoading = ref(false)
const detailLoading = ref(false)
const actionLoadingId = ref<number | null>(null)
const isView = ref(false)
const formData = ref<MallSupplierRegistration>(createEmptyForm())
const dialogTitle = computed(() => isView.value ? t('mallSupplier.details') : t('mallSupplier.register'))

function createEmptyForm(): MallSupplierRegistration {
  return {
    supplierName: '',
    contactPerson: '',
    contactPhone: '',
    contactEmail: '',
    address: '',
    businessLicense: '',
    legalPerson: ''
  }
}

const statusOptions = computed(() => [
  { label: t('mallSupplier.statusPending'), value: 0 },
  { label: t('mallSupplier.statusActive'), value: 1 },
  { label: t('mallSupplier.statusSuspended'), value: 2 },
  { label: t('mallSupplier.statusDisabled'), value: 3 }
])
const verificationStatusOptions = computed(() => [
  { label: t('mallSupplier.verificationNotSubmitted'), value: 0 },
  { label: t('mallSupplier.verificationPending'), value: 1 },
  { label: t('mallSupplier.verificationApproved'), value: 2 },
  { label: t('mallSupplier.verificationRejected'), value: 3 }
])
const levelOptions = computed(() => [
  { label: t('mallSupplier.levelA'), value: 1 },
  { label: t('mallSupplier.levelB'), value: 2 },
  { label: t('mallSupplier.levelC'), value: 3 },
  { label: t('mallSupplier.levelD'), value: 4 }
])

let disposed = false
let listRequestId = 0
let detailRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})

const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const isDismissed = (error: unknown) => error === 'cancel' || error === 'close'

const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getMallSupplierListAPI()
    if (disposed || requestId !== listRequestId) return
    list.value = response.data ?? []
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load mall suppliers:', error)
    ElMessage.error(t('mallSupplier.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleAdd = () => {
  detailRequestId += 1
  detailLoading.value = false
  isView.value = false
  formData.value = createEmptyForm()
  dialogVisible.value = true
}

const applyMallSupplierDetails = (data: NonNullable<Awaited<ReturnType<typeof getMallSupplierByIdAPI>>['data']>) => {
  formData.value = {
    supplierName: data.supplierName || '',
    contactPerson: data.contactPerson || '',
    contactPhone: data.contactPhone || '',
    contactEmail: data.contactEmail || '',
    address: data.address || '',
    businessLicense: data.businessLicense || '',
    legalPerson: data.legalPerson || ''
  }
  isView.value = true
  dialogVisible.value = true
}

const reportMallSupplierLoadFailure = (error: unknown) => {
  console.error('Failed to load mall supplier details:', error)
  ElMessage.error(t('mallSupplier.loadDetailsFailed'))
}

const handleView = async (row: MallSupplier) => {
  if (!isValidId(row.id)) return ElMessage.warning(t('mallSupplier.invalidSupplierId'))
  const requestId = ++detailRequestId
  detailLoading.value = true
  try {
    const response = await getMallSupplierByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    if (!response.data) throw new Error('Supplier detail response is empty')
    applyMallSupplierDetails(response.data)
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    reportMallSupplierLoadFailure(error)
  } finally {
    if (!disposed && requestId === detailRequestId) detailLoading.value = false
  }
}

const validateRegistration = () => {
  const form = formData.value
  if (
    !form.supplierName.trim() ||
    !form.contactPerson.trim() ||
    !form.contactPhone.trim() ||
    !form.contactEmail.trim() ||
    !form.address.trim() ||
    !form.businessLicense.trim() ||
    !form.legalPerson.trim()
  ) {
    ElMessage.warning(t('mallSupplier.fillRequiredFields'))
    return false
  }
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.contactEmail.trim())) {
    ElMessage.warning(t('mallSupplier.invalidEmail'))
    return false
  }
  return true
}

const buildRegistrationPayload = (): MallSupplierRegistration => ({
  supplierName: formData.value.supplierName.trim(),
  contactPerson: formData.value.contactPerson.trim(),
  contactPhone: formData.value.contactPhone.trim(),
  contactEmail: formData.value.contactEmail.trim(),
  address: formData.value.address.trim(),
  businessLicense: formData.value.businessLicense.trim(),
  legalPerson: formData.value.legalPerson.trim()
})

const handleSubmit = async () => {
  if (dialogLoading.value || isView.value || !validateRegistration()) return
  dialogLoading.value = true
  try {
    await registerMallSupplierAPI(buildRegistrationPayload())
    if (disposed) return
    ElMessage.success(t('mallSupplier.registerSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to register mall supplier:', error)
    ElMessage.error(t('mallSupplier.registerFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const runSupplierAction = async (row: MallSupplier, action: (supplierId: number) => Promise<void>) => {
  if (!isValidId(row.id) || actionLoadingId.value !== null) {
    if (!isValidId(row.id)) ElMessage.warning(t('mallSupplier.invalidSupplierId'))
    return
  }
  const supplierId = row.id
  actionLoadingId.value = supplierId
  try {
    await action(supplierId)
    if (!disposed) await getList()
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to process mall supplier:', error)
    ElMessage.error(t('mallSupplier.actionFailed'))
  } finally {
    if (!disposed) actionLoadingId.value = null
  }
}

const handleSubmitVerification = (row: MallSupplier) =>
  runSupplierAction(row, async supplierId => {
    await ElMessageBox.confirm(
      t('mallSupplier.confirmSubmitVerification', { name: row.supplierName }),
      t('common.confirm'),
      {
        confirmButtonText: t('common.confirm'),
        cancelButtonText: t('common.cancel'),
        type: 'warning'
      }
    )
    await submitMallSupplierVerificationAPI(supplierId)
    ElMessage.success(t('mallSupplier.verificationSubmitted'))
  })

const parseVerificationDecision = (value: string) => {
  const decision = value.trim().toLowerCase()
  if (decision === 'approve' || decision === 'reject') return decision
  ElMessage.warning(t('mallSupplier.invalidVerificationDecision'))
  return null
}

const handleVerify = (row: MallSupplier) =>
  runSupplierAction(row, async supplierId => {
    const { value } = await ElMessageBox.prompt(
      t('mallSupplier.verifyPrompt', { name: row.supplierName }),
      t('mallSupplier.verifyTitle'),
      {
        confirmButtonText: t('common.submit'),
        cancelButtonText: t('common.cancel'),
        inputPlaceholder: t('mallSupplier.verifyInputPlaceholder')
      }
    )
    const decision = parseVerificationDecision(value)
    if (!decision) return
    await verifyMallSupplierAPI({
      supplierId,
      approved: decision === 'approve',
      reason: decision === 'approve' ? t('mallSupplier.approvedByAdmin') : t('mallSupplier.rejectedByAdmin')
    })
    ElMessage.success(t('mallSupplier.verificationCompleted'))
  })

const handleScore = (row: MallSupplier) =>
  runSupplierAction(row, async supplierId => {
    const { value } = await ElMessageBox.prompt(
      t('mallSupplier.scorePrompt', { name: row.supplierName, score: row.score ?? 0 }),
      t('mallSupplier.scoreTitle'),
      {
        confirmButtonText: t('common.submit'),
        cancelButtonText: t('common.cancel'),
        inputPlaceholder: t('mallSupplier.scoreInputPlaceholder')
      }
    )
    const delta = Number(value.trim())
    if (!value.trim() || !Number.isSafeInteger(delta)) {
      ElMessage.warning(t('mallSupplier.invalidScoreDelta'))
      return
    }
    await updateMallSupplierScoreAPI(supplierId, delta)
    ElMessage.success(t('mallSupplier.scoreUpdated'))
  })

const handleViewPerformance = (row: MallSupplier) =>
  runSupplierAction(row, async supplierId => {
    const response = await getMallSupplierPerformanceAPI(supplierId)
    const performance = response.data
    const details = [
      t('mallSupplier.performanceOrders', { count: performance.orderCount }),
      t('mallSupplier.performanceOnTimeDelivery', { rate: (performance.onTimeDeliveryRate * 100).toFixed(1) }),
      t('mallSupplier.performanceQualityScore', { score: performance.qualityScore }),
      t('mallSupplier.performanceResponseTime', { hours: performance.responseTime }),
      t('mallSupplier.performanceOverallScore', { score: performance.overallScore })
    ].join('\n')
    await ElMessageBox.alert(details, t('mallSupplier.performanceTitle', { name: row.supplierName }), {
      confirmButtonText: t('common.confirm')
    })
  })

const getStatusTag = (status: number): 'info' | 'success' | 'warning' | 'danger' => {
  const map: Record<number, 'info' | 'success' | 'warning' | 'danger'> = {
    0: 'info',
    1: 'success',
    2: 'warning',
    3: 'danger'
  }
  return map[status] || 'info'
}

const getStatusText = (status: number) =>
  statusOptions.value.find(item => item.value === status)?.label ?? t('mallSupplier.unknown')

const getVerificationTag = (status: number): 'info' | 'warning' | 'success' | 'danger' => {
  const map: Record<number, 'info' | 'warning' | 'success' | 'danger'> = {
    0: 'info',
    1: 'warning',
    2: 'success',
    3: 'danger'
  }
  return map[status] || 'info'
}

const getVerificationText = (status: number) =>
  verificationStatusOptions.value.find(item => item.value === status)?.label ?? t('mallSupplier.unknown')

const getLevelText = (level: number | undefined) =>
  levelOptions.value.find(item => item.value === level)?.label ?? '-'

onMounted(getList)
</script>


<template>
  <div class="mall-supplier-container">
    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('mallSupplier.register') }}</el-button>
      </div>

      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="id"  :label="t('mallSupplier.id')" width="70" />
        <el-table-column prop="supplierCode"  :label="t('mallSupplier.code')" width="130" />
        <el-table-column prop="supplierName"  :label="t('mallSupplier.name')" min-width="150" />
        <el-table-column prop="contactPerson"  :label="t('mallSupplier.contactPerson')" width="110" />
        <el-table-column prop="contactPhone"  :label="t('mallSupplier.contactPhone')" width="120" />
        <el-table-column prop="legalPerson"  :label="t('mallSupplier.legalPerson')" width="120" />
        <el-table-column prop="status"  :label="t('mallSupplier.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusTag(row.status)">{{ getStatusText(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="verificationStatus"  :label="t('mallSupplier.verification')" width="120">
          <template #default="{ row }">
            <el-tag :type="getVerificationTag(row.verificationStatus)">{{ getVerificationText(row.verificationStatus) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="supplierLevel"  :label="t('mallSupplier.level')" width="70">
          <template #default="{ row }">
            {{ getLevelText(row.supplierLevel) }}
          </template>
        </el-table-column>
        <el-table-column prop="score"  :label="t('mallSupplier.score')" width="70" />
        <el-table-column prop="createTime"  :label="t('mallSupplier.createdAt')" width="170">
          <template #default="{ row }">
            {{ row.createTime ? formatDateTime(row.createTime) : '-' }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('common.operations')" width="280" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" :icon="View" :loading="detailLoading" @click="handleView(row)">{{ t('common.view') }}</el-button>
            <el-button v-if="row.verificationStatus === 0" link type="warning" size="small" :loading="actionLoadingId === row.id" @click="handleSubmitVerification(row)">{{ t('mallSupplier.submitVerification') }}</el-button>
            <el-button v-if="row.verificationStatus === 1" link type="success" size="small" :loading="actionLoadingId === row.id" @click="handleVerify(row)">{{ t('mallSupplier.verify') }}</el-button>
            <el-button link type="info" size="small" :loading="actionLoadingId === row.id" @click="handleViewPerformance(row)">{{ t('mallSupplier.performance') }}</el-button>
            <el-button link type="primary" size="small" :loading="actionLoadingId === row.id" @click="handleScore(row)">{{ t('mallSupplier.updateScore') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog
      v-model="dialogVisible"
      :title="dialogTitle"
      width="min(600px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <el-form v-loading="dialogLoading" :model="formData" label-width="140px">
        <el-form-item  :label="t('mallSupplier.name')" required prop="supplierName">
          <el-input v-model="formData.supplierName" :disabled="isView" />
        </el-form-item>
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('mallSupplier.contactPerson')" required prop="contactPerson">
              <el-input v-model="formData.contactPerson" :disabled="isView" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('mallSupplier.contactPhone')" required prop="contactPhone">
              <el-input v-model="formData.contactPhone" :disabled="isView" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-form-item  :label="t('mallSupplier.contactEmail')" required prop="contactEmail">
          <el-input v-model="formData.contactEmail" :disabled="isView" />
        </el-form-item>
        <el-form-item  :label="t('mallSupplier.address')" required prop="address">
          <el-input v-model="formData.address" type="textarea" :rows="2" :disabled="isView" />
        </el-form-item>
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('mallSupplier.legalPerson')" prop="legalPerson">
              <el-input v-model="formData.legalPerson" :disabled="isView" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('mallSupplier.businessLicense')" required prop="businessLicense">
              <el-input v-model="formData.businessLicense" :disabled="isView" />
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ isView ? t('common.close') : t('common.cancel') }}</el-button>
        <el-button v-if="!isView" type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.mall-supplier-container {
  padding: 20px;
}

.table-card .toolbar {
  margin-bottom: 15px;
}
</style>
