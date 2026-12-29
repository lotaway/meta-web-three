<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useI18n } from 'vue-i18n'
import { getReturnApplyByIdAPI, returnApplyUpdateStatusAPI } from '@/apis/returnApply'
import { getCompanyAddressListAPI } from '@/apis/companyAddress'
import { formatDateTime } from '@/utils/datetime'
import type { OmsOrderReturnApply, OmsUpdateStatusParam } from '@/types/returnApply'
import type { OmsCompanyAddress } from '@/types/companyAddress'

const { t } = useI18n()
const route = useRoute()
const router = useRouter()

const applicationId = computed(() => {
  const value = Array.isArray(route.query.id) ? route.query.id[0] : route.query.id
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})

const orderReturnApply = ref<OmsOrderReturnApply | null>(null)
const companyAddressList = ref<OmsCompanyAddress[]>([])
const loading = ref(false)
const submitting = ref(false)
let disposed = false
let detailRequestId = 0
let addressRequestId = 0

const updateStatusParam = ref<OmsUpdateStatusParam>({
  id: 0,
  companyAddressId: 0,
  handleNote: '',
  receiveNote: '',
  returnAmount: 0,
  status: 0
})

onBeforeUnmount(() => {
  disposed = true
  detailRequestId += 1
  addressRequestId += 1
})

const productList = computed(() => orderReturnApply.value ? [orderReturnApply.value] : [])
const proofPics = computed(() => orderReturnApply.value?.proofPics?.split(',').map(value => value.trim()).filter(Boolean) ?? [])
const totalAmount = computed(() => {
  const application = orderReturnApply.value
  return application ? application.productRealPrice * application.productCount : 0
})

const currentAddress = computed(() => {
  const addressId = updateStatusParam.value.companyAddressId
  return companyAddressList.value.find(item => item.id === addressId)
})

const formatStatus = (status?: number) => {
  const labels: Record<number, string> = {
    0: t('returnApplyDetail.statusPending'),
    1: t('returnApplyDetail.statusReturning'),
    2: t('returnApplyDetail.statusCompleted'),
    3: t('returnApplyDetail.statusRejected')
  }
  return labels[status ?? -1] || t('returnApplyDetail.statusUnknown')
}

const formatRegion = (address?: OmsCompanyAddress) =>
  [address?.province, address?.city, address?.region].filter(Boolean).join(' ')

const applyReturnApplyDetail = (id: number, response: Awaited<ReturnType<typeof getReturnApplyByIdAPI>>) => {
  orderReturnApply.value = response.data
  updateStatusParam.value.id = id
  if (response.data.status !== 1 && response.data.status !== 2) return
  updateStatusParam.value.returnAmount = response.data.returnAmount
  updateStatusParam.value.companyAddressId = response.data.companyAddressId
}

const reportDetailLoadFailure = (error: unknown) => {
  console.error('Failed to load return application:', error)
  ElMessage.error(t('returnApplyDetail.loadFailed'))
}

const getDetail = async () => {
  const id = applicationId.value
  if (!id) return ElMessage.error(t('returnApplyDetail.invalidId'))
  const requestId = ++detailRequestId
  loading.value = true
  try {
    const response = await getReturnApplyByIdAPI(id)
    if (!disposed && requestId === detailRequestId) applyReturnApplyDetail(id, response)
  } catch (error: unknown) {
    if (!disposed && requestId === detailRequestId) reportDetailLoadFailure(error)
  } finally {
    if (!disposed && requestId === detailRequestId) loading.value = false
  }
}

const getCompanyAddressList = async () => {
  const requestId = ++addressRequestId
  try {
    const response = await getCompanyAddressListAPI()
    if (disposed || requestId !== addressRequestId) return
    companyAddressList.value = response.data || []
    const defaultAddress = companyAddressList.value.find(item => item.receiveStatus === 1)
    if (defaultAddress && !updateStatusParam.value.companyAddressId) {
      updateStatusParam.value.companyAddressId = defaultAddress.id
    }
  } catch (error: unknown) {
    if (disposed || requestId !== addressRequestId) return
    console.error('Failed to load return addresses:', error)
    ElMessage.error(t('returnApplyDetail.addressLoadFailed'))
  }
}

onMounted(() => {
  getDetail()
  getCompanyAddressList()
})

const handleViewOrder = () => {
  const orderId = orderReturnApply.value?.orderId
  if (!Number.isSafeInteger(orderId) || !orderId || orderId <= 0) return
  router.push({ path: '/oms/orderDetail', query: { id: orderId } })
}

const validateStatusUpdate = (status: number) => {
  if (![1, 2, 3].includes(status)) return false
  if (status === 1 && !validateRefundStatus()) return false
  if (status === 3 && !updateStatusParam.value.handleNote.trim()) {
    ElMessage.warning(t('returnApplyDetail.rejectionReasonRequired'))
    return false
  }
  return true
}

const validateRefundStatus = () => {
  const amount = updateStatusParam.value.returnAmount
  if (!Number.isFinite(amount) || amount < 0 || amount > totalAmount.value) {
    ElMessage.warning(t('returnApplyDetail.invalidRefundAmount'))
    return false
  }
  if (!Number.isSafeInteger(updateStatusParam.value.companyAddressId) || updateStatusParam.value.companyAddressId <= 0) {
    ElMessage.warning(t('returnApplyDetail.selectAddress'))
    return false
  }
  return true
}

const confirmStatusUpdate = () => ElMessageBox.confirm(
  t('returnApplyDetail.confirmStatusChange'),
  t('common.confirm'),
  { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' }
)

const buildStatusUpdatePayload = (id: number, status: number) => ({
  ...updateStatusParam.value,
  id,
  status,
  handleNote: updateStatusParam.value.handleNote.trim(),
  receiveNote: updateStatusParam.value.receiveNote.trim()
})

const reportStatusUpdateFailure = (error: unknown) => {
  if (error === 'cancel' || error === 'close') return
  console.error('Failed to update return application:', error)
  ElMessage.error(t('returnApplyDetail.operationFailed'))
}

const handleUpdateStatus = async (status: number) => {
  const id = applicationId.value
  if (!id || submitting.value || !orderReturnApply.value || !validateStatusUpdate(status)) return
  submitting.value = true
  try {
    await confirmStatusUpdate()
    await returnApplyUpdateStatusAPI(id, buildStatusUpdatePayload(id, status))
    if (!disposed) completeStatusUpdate()
  } catch (error: unknown) {
    if (!disposed) reportStatusUpdateFailure(error)
  } finally {
    if (!disposed) submitting.value = false
  }
}

const completeStatusUpdate = () => {
  ElMessage.success(t('returnApplyDetail.operationSuccess'))
  router.back()
}
</script>

<template>
  <div class="detail-container" v-loading="loading">
    <template v-if="orderReturnApply">
    <el-card shadow="never">
      <span class="font-title-medium">{{ t('oms.returnProducts') }}</span>
      <el-table border class="standard-margin" :data="productList">
        <el-table-column :label="t('product.productImage')" width="160" align="center">
          <template #default="scope">
            <img style="height:80px" :src="scope.row.productPic" :alt="scope.row.productName || t('imageAlt.productImage')">
          </template>
        </el-table-column>
        <el-table-column :label="t('returnApplyDetail.productName')" align="center">
          <template #default="scope">
            <span class="font-small">{{ scope.row.productName }}</span><br>
            <span class="font-small">{{ t('product.brand') }}{{ scope.row.productBrand }}</span>
          </template>
        </el-table-column>
        <el-table-column :label="t('returnApplyDetail.priceSku')" width="180" align="center">
          <template #default="scope">
            <span class="font-small">{{ t('oms.price') }}{{ scope.row.productRealPrice }}</span><br>
            <span class="font-small">{{ t('oms.skuNo') }}{{ scope.row.productId }}</span>
          </template>
        </el-table-column>
        <el-table-column :label="t('returnApplyDetail.attributes')" width="180" align="center">
          <template #default="scope">{{ scope.row.productAttr }}</template>
        </el-table-column>
        <el-table-column :label="t('returnApplyDetail.quantity')" width="100" align="center">
          <template #default="scope">{{ scope.row.productCount }}</template>
        </el-table-column>
        <el-table-column :label="t('returnApplyDetail.subtotal')" width="100" align="center">
          <template>￥{{ totalAmount }}</template>
        </el-table-column>
      </el-table>
      <div style="float:right;margin-top:15px;margin-bottom:15px">
        <span class="font-title-medium">{{ t('returnApplyDetail.total') }}：</span>
        <span class="font-title-medium color-danger">￥{{ totalAmount }}</span>
      </div>
    </el-card>
    <el-card shadow="never" class="standard-margin">
      <span class="font-title-medium">{{ t('returnApplyDetail.serviceInfo') }}</span>
      <div class="form-container-border">
        <el-row>
          <el-col :xs="24" :sm="6" :md="6" class="form-border form-left-bg font-small">{{ t('returnApplyDetail.serviceNo') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.id }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.applicationStatus') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ formatStatus(orderReturnApply.status) }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="24" :sm="6" :md="6" class="form-border form-left-bg font-small" style="height:50px;line-height:30px">{{ t('returnApplyDetail.orderNo') }}
          </el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18" style="height:50px">
            {{ orderReturnApply.orderSn }}
            <el-button type="text" size="small" @click="handleViewOrder">{{ t('returnApplyDetail.viewOrder') }}</el-button>
          </el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.applyTime') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ formatDateTime(orderReturnApply.createTime) }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.userAccount') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.memberUsername }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.contact') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.returnName }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.phone') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.returnPhone }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.returnReason') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.reason }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.description') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.description }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6" style="height:100px;line-height:80px">{{ t('returnApplyDetail.proofImages') }}
          </el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18" style="height:100px">
            <img v-for="(item, index) in proofPics" style="width:80px;height:80px" :src="item" :key="item" :alt="`${t('imageAlt.proofImage')} ${index + 1}`">
          </el-col>
        </el-row>
      </div>
      <div class="form-container-border">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.orderAmount') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">￥{{ totalAmount }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6" style="height:52px;line-height:32px">{{ t('returnApplyDetail.refundAmount') }}
          </el-col>
          <el-col class="form-border font-small" style="height:52px"  :xs="24" :sm="18" :span="18">
            ￥
            <el-input-number size="small" v-model="updateStatusParam.returnAmount" :disabled="orderReturnApply.status !== 0"
              class="apply-field"></el-input-number>
          </el-col>
        </el-row>
        <div v-show="orderReturnApply.status !== 3">
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6" style="height:52px;line-height:32px">{{ t('returnApplyDetail.receivingPoint') }}
            </el-col>
            <el-col class="form-border font-small" style="height:52px"  :xs="24" :sm="18" :span="18">
              <el-select size="small" class="apply-field" :disabled="orderReturnApply.status !== 0"
                v-model="updateStatusParam.companyAddressId"
                :placeholder="t('returnApplyDetail.selectAddress')">
                <el-option v-for="address in companyAddressList" :key="address.id" :value="address.id"
                  :label="address.addressName">
                </el-option>
              </el-select>
            </el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.recipientName') }}</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ currentAddress?.name }}</el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.region') }}</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ formatRegion(currentAddress)
              }}</el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.detailAddress') }}</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ currentAddress?.detailAddress }}</el-col>
          </el-row>
          <el-row>
            <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.phone') }}</el-col>
            <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ currentAddress?.phone }}</el-col>
          </el-row>
        </div>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status !== 0">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.handler') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.handleMan }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.handleTime') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ formatDateTime(orderReturnApply.handleTime) }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.handleRemark') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.handleNote }}</el-col>
        </el-row>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status === 2">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.receiver') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.receiveMan }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.receiveTime') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ formatDateTime(orderReturnApply.receiveTime) }}</el-col>
        </el-row>
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6">{{ t('returnApplyDetail.receiveRemark') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">{{ orderReturnApply.receiveNote }}</el-col>
        </el-row>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status === 0">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6"
            style="height:52px;line-height:32px">{{ t('returnApplyDetail.handleRemark') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">
            <el-input size="small" v-model="updateStatusParam.handleNote"
              class="apply-field" :placeholder="t('returnApplyDetail.handleRemarkPlaceholder')"></el-input>
          </el-col>
        </el-row>
      </div>
      <div class="form-container-border" v-show="orderReturnApply.status === 1">
        <el-row>
          <el-col class="form-border form-left-bg font-small" :xs="24" :sm="6" :md="6" :span="6"
            style="height:52px;line-height:32px">{{ t('returnApplyDetail.receiveRemark') }}</el-col>
          <el-col class="form-border font-small" :xs="24" :sm="18" :md="18" :span="18">
            <el-input size="small" v-model="updateStatusParam.receiveNote"
              class="apply-field" :placeholder="t('returnApplyDetail.receiveRemarkPlaceholder')"></el-input>
          </el-col>
        </el-row>
      </div>
      <div style="margin-top:15px;text-align: center" v-show="orderReturnApply.status === 0">
        <el-button type="primary" size="small" :loading="submitting" @click="handleUpdateStatus(1)">{{ t('returnApplyDetail.confirmReturn') }}</el-button>
        <el-button type="danger" size="small" :loading="submitting" @click="handleUpdateStatus(3)">{{ t('returnApplyDetail.rejectReturn') }}</el-button>
      </div>
      <div style="margin-top:15px;text-align: center" v-show="orderReturnApply.status === 1">
        <el-button type="primary" size="small" :loading="submitting" @click="handleUpdateStatus(2)">{{ t('returnApplyDetail.confirmReceipt') }}</el-button>
      </div>
    </el-card>
    </template>
  </div>
</template>

<style scoped>
.detail-container {
  position: relative;
  left: 0;
  right: 0;
  width: calc(100% - 32px);
  max-width: 1080px;
  padding: 24px 0;
  margin: 20px auto;
}

.apply-field {
  width: 200px;
}

.standard-margin {
  margin-top: 15px;
}

.form-border {
  border-right: 1px solid #DCDFE6;
  border-bottom: 1px solid #DCDFE6;
  padding: 10px;
}

.form-container-border {
  border-left: 1px solid #DCDFE6;
  border-top: 1px solid #DCDFE6;
  margin-top: 15px;
}

.form-left-bg {
  background: #F2F6FC;
}
@media (max-width: 768px) {
  .apply-field {
    width: 100%;
    max-width: 100%;
  }

  .form-left-bg {
    height: auto !important;
    line-height: 1.5 !important;
  }
}
</style>
