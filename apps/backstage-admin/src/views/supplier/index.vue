<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Plus, Edit, View, Check, Close } from '@element-plus/icons-vue'
import {
  getSupplierListAPI,
  getSupplierByIdAPI,
  createSupplierAPI,
  updateSupplierAPI,
  updateSupplierAssessmentAPI,
  type Supplier,
  type SupplierQueryParam
} from '@/apis/supplier'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()
const listQuery = ref<SupplierQueryParam>({ pageNum: 1, pageSize: 10 })
const list = ref<Supplier[]>([])
const listLoading = ref(true)
const total = ref(0)
const dialogVisible = ref(false)
const dialogLoading = ref(false)
const isEdit = ref(false)
const viewMode = ref(false)
const assessmentLoadingId = ref<number | null>(null)
const formData = ref<Supplier>(createEmptySupplierForm())

function createEmptySupplierForm(): Supplier {
  return {
    supplierCode: '',
    supplierName: '',
    name: '',
    supplierType: '',
    province: '',
    city: '',
    address: '',
    contact: '',
    contactPerson: '',
    contactPhone: '',
    phone: '',
    email: '',
    status: 'ACTIVE',
    creditLimit: 0,
    paymentTerms: '',
    category: '',
    score: 0,
    level: '',
    assessmentLevel: ''
  }
}

const statusOptions = computed(() => [
  { label: t('supplier.statusActive'), value: 'ACTIVE' },
  { label: t('supplier.statusInactive'), value: 'INACTIVE' },
  { label: t('supplier.statusSuspended'), value: 'SUSPENDED' }
])
const supplierTypeOptions = computed(() => [
  { label: t('supplier.typeManufacturer'), value: 'MANUFACTURER' },
  { label: t('supplier.typeDistributor'), value: 'DISTRIBUTOR' },
  { label: t('supplier.typeAgent'), value: 'AGENT' }
])
const categoryOptions = computed(() => [
  { label: t('supplier.categoryRawMaterial'), value: 'RAW_MATERIAL' },
  { label: t('supplier.categoryComponents'), value: 'COMPONENTS' },
  { label: t('supplier.categoryPackaging'), value: 'PACKAGING' },
  { label: t('supplier.categoryEquipment'), value: 'EQUIPMENT' },
  { label: t('supplier.categoryServices'), value: 'SERVICES' }
])
const levelOptions = computed(() => [
  { label: t('supplier.levelA'), value: 'A' },
  { label: t('supplier.levelB'), value: 'B' },
  { label: t('supplier.levelC'), value: 'C' },
  { label: t('supplier.levelD'), value: 'D' }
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
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getSupplierListAPI(params)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data ?? []
    total.value = list.value.length
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load suppliers:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handleAdd = () => {
  detailRequestId += 1
  dialogLoading.value = false
  isEdit.value = false
  viewMode.value = false
  formData.value = createEmptySupplierForm()
  dialogVisible.value = true
}

const loadSupplierDetail = async (row: Supplier, readOnly: boolean, requestId: number) => {
  try {
    const response = await getSupplierByIdAPI(row.id)
    if (!disposed && requestId === detailRequestId) {
      formData.value = response.data ?? row
      isEdit.value = !readOnly
      viewMode.value = readOnly
      dialogVisible.value = true
    }
  } catch (error: unknown) {
    if (!disposed && requestId === detailRequestId) reportSupplierDetailFailure(error)
  } finally {
    if (!disposed && requestId === detailRequestId) dialogLoading.value = false
  }
}

const reportSupplierDetailFailure = (error: unknown) => {
  console.error('Failed to load supplier details:', error)
  ElMessage.error(t('message.operationFailed'))
}

const loadSupplier = async (row: Supplier, readOnly: boolean) => {
  if (!isValidId(row.id)) return ElMessage.warning(t('supplier.invalidSupplierId'))
  const requestId = ++detailRequestId
  dialogLoading.value = true
  await loadSupplierDetail(row, readOnly, requestId)
}

const handleEdit = (row: Supplier) => loadSupplier(row, false)
const handleView = (row: Supplier) => loadSupplier(row, true)

const validateSupplierForm = () => {
  const form = formData.value
  if (!form.supplierCode.trim() || !form.supplierName.trim() || !form.supplierType || !form.category) {
    ElMessage.warning(t('supplier.fillRequiredFields'))
    return false
  }
  if (form.email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(form.email)) {
    ElMessage.warning(t('supplier.invalidEmail'))
    return false
  }
  const creditLimit = form.creditLimit ?? 0
  if (!Number.isFinite(creditLimit) || creditLimit < 0) {
    ElMessage.warning(t('supplier.invalidCreditLimit'))
    return false
  }
  return true
}

const buildSupplierPayload = (): Supplier => ({
  ...formData.value,
  supplierCode: formData.value.supplierCode.trim(),
  supplierName: formData.value.supplierName.trim(),
  name: formData.value.name?.trim() || undefined,
  contactPerson: formData.value.contactPerson?.trim() || undefined,
  contactPhone: formData.value.contactPhone?.trim() || undefined,
  phone: formData.value.phone?.trim() || undefined,
  email: formData.value.email?.trim() || undefined,
  address: formData.value.address?.trim() || undefined,
  province: formData.value.province?.trim() || undefined,
  city: formData.value.city?.trim() || undefined,
  paymentTerms: formData.value.paymentTerms?.trim() || undefined
})

const validateSupplierId = (supplierId: number | undefined) => {
  if (!isEdit.value || isValidId(supplierId)) return true
  ElMessage.warning(t('supplier.invalidSupplierId'))
  return false
}

const saveSupplier = (supplierId: number | undefined, payload: Supplier) =>
  isEdit.value && isValidId(supplierId)
    ? updateSupplierAPI(supplierId, payload)
    : createSupplierAPI(payload)

const completeSupplierSave = async () => {
  dialogVisible.value = false
  ElMessage.success(t('message.operationSuccess'))
  await getList()
}

const reportSupplierSaveFailure = (error: unknown) => {
  console.error('Failed to save supplier:', error)
  ElMessage.error(t('message.operationFailed'))
}

const handleSubmit = async () => {
  if (dialogLoading.value || viewMode.value || !validateSupplierForm()) return
  const supplierId = formData.value.id
  if (!validateSupplierId(supplierId)) return
  dialogLoading.value = true
  try {
    await saveSupplier(supplierId, buildSupplierPayload())
    if (!disposed) await completeSupplierSave()
  } catch (error: unknown) {
    if (!disposed) reportSupplierSaveFailure(error)
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const getLevelLabel = (level: string) =>
  levelOptions.value.find(item => item.value === level)?.label ?? level

const confirmSupplierAssessment = (level: string) => ElMessageBox.confirm(
  t('supplier.assessmentConfirm', { level: getLevelLabel(level) }),
  t('dialog.title'),
  { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' }
)

const completeSupplierAssessment = async () => {
  ElMessage.success(t('message.operationSuccess'))
  await getList()
}

const reportAssessmentFailure = (error: unknown) => {
  if (isDismissed(error)) return
  console.error('Failed to update supplier assessment:', error)
  ElMessage.error(t('message.operationFailed'))
}

const handleAssessment = async (row: Supplier, level: string) => {
  if (!isValidId(row.id) || !levelOptions.value.some(item => item.value === level) || assessmentLoadingId.value !== null) return
  assessmentLoadingId.value = row.id
  try {
    await confirmSupplierAssessment(level)
    await updateSupplierAssessmentAPI(row.id, level)
    if (!disposed) await completeSupplierAssessment()
  } catch (error: unknown) {
    if (!disposed) reportAssessmentFailure(error)
  } finally {
    if (!disposed) assessmentLoadingId.value = null
  }
}

const getStatusType = (status: string): 'success' | 'warning' | 'info' | 'danger' | undefined => {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    ACTIVE: 'success',
    INACTIVE: 'info',
    SUSPENDED: 'warning'
  }
  return map[status]
}

const getStatusLabel = (status: string | undefined) =>
  statusOptions.value.find(item => item.value === status)?.label ?? status ?? '-'

const getSupplierTypeLabel = (type: string | undefined) =>
  supplierTypeOptions.value.find(item => item.value === type)?.label ?? type ?? '-'

const getLevelType = (level: string): 'success' | 'warning' | 'info' | 'danger' | undefined => {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    A: 'success',
    B: 'warning',
    C: 'info',
    D: 'danger'
  }
  return map[level]
}

const getLevelDisplay = (level: string | undefined) =>
  level ? getLevelLabel(level) : '-'

onMounted(getList)
</script>


<template>
  <div class="supplier-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('supplier.status')">
          <el-select v-model="listQuery.status" :placeholder="t('supplier.statusPlaceholder')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('supplier.category')">
          <el-select v-model="listQuery.category" :placeholder="t('supplier.categoryPlaceholder')" clearable>
            <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button :icon="Close" @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('common.add') }}</el-button>
      </div>

      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="supplierCode" :label="t('supplier.code')" width="120" />
        <el-table-column prop="supplierName" :label="t('supplier.name')" min-width="150" />
        <el-table-column prop="supplierType" :label="t('supplier.type')" width="120">
          <template #default="{ row }">{{ getSupplierTypeLabel(row.supplierType) }}</template>
        </el-table-column>
        <el-table-column prop="contactPerson" :label="t('supplier.contactPerson')" width="100" />
        <el-table-column prop="contactPhone" :label="t('supplier.phone')" width="130" />
        <el-table-column prop="province" :label="t('supplier.province')" width="100" />
        <el-table-column prop="city" :label="t('supplier.city')" width="100" />
        <el-table-column prop="status" :label="t('supplier.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status || '')">{{ getStatusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="level" :label="t('supplier.level')" width="100">
          <template #default="{ row }">
            <el-tag v-if="row.level" :type="getLevelType(row.level)">{{ getLevelDisplay(row.level) }}</el-tag>
            <span v-else>-</span>
          </template>
        </el-table-column>
        <el-table-column prop="score" :label="t('supplier.score')" width="80" />
        <el-table-column :label="t('common.actions')" width="200" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row as Supplier)">{{ t('common.view') }}</el-button>
            <el-button link type="primary" size="small" @click="handleEdit(row as Supplier)">{{ t('common.edit') }}</el-button>
            <el-dropdown @command="(cmd: string) => handleAssessment(row as Supplier, cmd)">
              <el-button link type="primary" size="small" :loading="assessmentLoadingId === row.id">{{ t('supplier.assess') }}</el-button>
              <template #dropdown>
                <el-dropdown-menu>
                  <el-dropdown-item v-for="item in levelOptions" :key="item.value" :command="item.value">{{ item.label }}</el-dropdown-item>
                </el-dropdown-menu>
              </template>
            </el-dropdown>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog
      v-model="dialogVisible"
      :title="viewMode ? t('supplier.detail') : (isEdit ? t('supplier.edit') : t('supplier.add'))"
      width="min(700px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <el-form v-loading="dialogLoading" :model="formData" label-width="120px">
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.code')" required>
              <el-input v-model="formData.supplierCode" :disabled="isEdit || viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.name')" required>
              <el-input v-model="formData.supplierName" :disabled="viewMode" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.type')" required>
              <el-select v-model="formData.supplierType" :disabled="viewMode" style="width: 100%">
                <el-option v-for="item in supplierTypeOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.category')" required>
              <el-select v-model="formData.category" :disabled="viewMode" style="width: 100%">
                <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.contactPerson')">
              <el-input v-model="formData.contactPerson" :disabled="viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.contactPhone')">
              <el-input v-model="formData.contactPhone" :disabled="viewMode" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.phone')">
              <el-input v-model="formData.phone" :disabled="viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.email')">
              <el-input v-model="formData.email" :disabled="viewMode" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :md="8">
            <el-form-item :label="t('supplier.province')">
              <el-input v-model="formData.province" :disabled="viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :md="8">
            <el-form-item :label="t('supplier.city')">
              <el-input v-model="formData.city" :disabled="viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :md="8">
            <el-form-item :label="t('supplier.address')">
              <el-input v-model="formData.address" :disabled="viewMode" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.status')">
              <el-select v-model="formData.status" :disabled="viewMode" style="width: 100%">
                <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.creditLimit')">
              <el-input-number v-model="formData.creditLimit" :min="0" :disabled="viewMode" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.paymentTerms')">
              <el-input v-model="formData.paymentTerms" :disabled="viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item :label="t('supplier.level')">
              <el-select v-model="formData.level" :disabled="viewMode" style="width: 100%">
                <el-option v-for="item in levelOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button v-if="!viewMode" type="primary" :loading="dialogLoading" @click="handleSubmit">
          {{ t('common.submit') }}
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.supplier-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card .toolbar {
  margin-bottom: 15px;
}
</style>