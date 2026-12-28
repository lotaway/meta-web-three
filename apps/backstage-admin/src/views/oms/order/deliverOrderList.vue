<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Tickets } from '@element-plus/icons-vue'
import { orderUpdateDeliveryAPI } from '@/apis/order'
import { getErrorMessage } from '@/utils/errorBoundary'
import type { OmsOrder, OmsOrderDeliveryParam } from '@/types/order'
import { useOrderStore } from '@/stores/order'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const router = useRouter()
const orderStore = useOrderStore()
const defaultLogisticsCompanies = ["顺丰快递", "圆通快递", "中通快递", "韵达快递"]
const list = ref<OmsOrder[]>([])
const companyOptions = ref<string[]>(defaultLogisticsCompanies)
const formatAddress = (order: OmsOrder) =>
  [order.receiverProvince, order.receiverCity, order.receiverRegion, order.receiverDetailAddress]
    .filter((part): part is string => Boolean(part))
    .join('')
onMounted(() => {
  list.value = orderStore.deliverOrderList
  orderStore.setDeliverOrderList([])
})
const cancel = () => {
  router.back()
}
const buildDeliveryParams = (): OmsOrderDeliveryParam[] =>
  list.value.map(item => ({
    orderId: item.id,
    deliverySn: item.deliverySn,
    deliveryCompany: item.deliveryCompany,
    deliveryPhone: item.deliveryPhone
  }))

const confirmDeliver = async () => {
  await ElMessageBox.confirm(t('dialog.confirmDeliver'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
  await orderUpdateDeliveryAPI(buildDeliveryParams())
  router.back()
  ElMessage({ type: 'success', message: t('oms.deliverySuccess') })
}

const confirm = async () => {
  try {
    await confirmDeliver()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}
</script>

<template>
  <div class="app-container">
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('oms.deliveryList') }}</span>
    </el-card>
    <div class="table-container">
      <el-table ref="deliverOrderTable" style="width: 100%;" :data="list" border>
        <el-table-column :label="t('oms.order.list.orderSn')" width="180" align="center">
          <template #default="scope">{{ scope.row.orderSn }}</template>
        </el-table-column>
        <el-table-column :label="t('oms.deliveryRecipient')" width="150" align="center">
          <template #default="scope">{{ scope.row.receiverName }}</template>
        </el-table-column>
        <el-table-column :label="t('oms.deliveryPhone')" width="160" align="center">
          <template #default="scope">{{ scope.row.receiverPhone }}</template>
        </el-table-column>
        <el-table-column :label="t('oms.deliveryPostalCode')" width="160" align="center">
          <template #default="scope">{{ scope.row.receiverPostCode }}</template>
        </el-table-column>
        <el-table-column :label="t('oms.deliveryAddress')" align="center">
          <template #default="scope">{{ formatAddress(scope.row as OmsOrder) }}</template>
        </el-table-column>
        <el-table-column :label="t('oms.deliveryMethod')" width="200" align="center">
          <template #default="scope">
            <el-select :placeholder="t('oms.selectCarrier')" v-model="scope.row.deliveryCompany">
              <el-option v-for="item in companyOptions" :key="item" :label="item" :value="item">
              </el-option>
            </el-select>
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.deliveryTrackingNumber')" width="180" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.deliverySn"></el-input>
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.deliveryCarrierPhone')" width="180" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.deliveryPhone"></el-input>
          </template>
        </el-table-column>
      </el-table>
      <div style="margin-top: 15px;text-align: center">
        <el-button @click="cancel">{{ t('common.cancel') }}</el-button>
        <el-button @click="confirm" type="primary">{{ t('common.confirm') }}</el-button>
      </div>
    </div>
  </div>
</template>

<style></style>
