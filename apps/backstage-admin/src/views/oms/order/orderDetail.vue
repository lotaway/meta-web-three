<script setup lang="ts">
import { Warning } from '@element-plus/icons-vue'
import { useI18n } from 'vue-i18n'
import type { CascaderOption } from 'element-plus'
import LogisticsDialog from '@/views/oms/order/components/logisticsDialog.vue'
import { formatDateTime } from '@/utils/datetime'
import { pcaTextArr } from 'element-china-area-data'
import { useOrderDetail } from './useOrderDetail'

const { t } = useI18n()

const {
  order,
  receiverDialogVisible,
  receiverInfo,
  selectedRegions,
  moneyDialogVisible,
  moneyInfo,
  closeDialogVisible,
  closeInfo,
  markOrderDialogVisible,
  markInfo,
  logisticsDialogVisible,
  formatNull,
  formatLongText,
  formatPayType,
  formatSourceType,
  formatOrderType,
  formatAddress,
  formatStatus,
  formatPayStatus,
  formatDeliverStatus,
  formatProductAttr,
  formatStepStatus,
  onSelectRegionChange,
  showUpdateReceiverDialog,
  handleUpdateReceiverInfo,
  showUpdateMoneyDialog,
  handleUpdateMoneyInfo,
  showCloseOrderDialog,
  handleCloseOrder,
  showMarkOrderDialog,
  handleMarkOrder,
  handleDeleteOrder,
  showLogisticsDialog
} = useOrderDetail()
</script>

<template>
  <div class="detail-container">
    <div>
      <el-steps :active="formatStepStatus(order.status)" finish-status="success" align-center>
        <el-step :title="t('oms.order.detail.stepSubmitOrder')" :description="order.createTime ? formatDateTime(order.createTime) : ''"></el-step>
        <el-step :title="t('oms.order.detail.stepPayOrder')" :description="order.paymentTime ? formatDateTime(order.paymentTime) : ''"></el-step>
        <el-step :title="t('oms.order.detail.stepPlatformDeliver')" :description="order.deliveryTime ? formatDateTime(order.deliveryTime) : ''"></el-step>
        <el-step :title="t('oms.order.detail.stepConfirmReceive')" :description="order.receiveTime ? formatDateTime(order.receiveTime) : ''"></el-step>
        <el-step :title="t('oms.order.detail.stepCompleteReview')" :description="order.commentTime ? formatDateTime(order.commentTime) : ''"></el-step>
      </el-steps>
    </div>
    <el-card shadow="never" style="margin-top: 15px">
      <div class="operate-container">
        <el-icon class="color-danger el-icon-middle" style="margin-left: 15px;">
          <Warning />
        </el-icon>
        <span class="color-danger">{{ t('oms.order.detail.currentStatus') }}：{{ formatStatus(order.status) }}</span>
        <div class="operate-button-container" v-show="order.status === 0">
          <el-button size="small" @click="showUpdateReceiverDialog">{{ t('oms.order.detail.btnModifyReceiver') }}</el-button>
          <el-button size="small" @click="showUpdateMoneyDialog">{{ t('oms.order.detail.btnModifyMoney') }}</el-button>
          <el-button size="small" @click="showCloseOrderDialog">{{ t('oms.order.detail.btnCloseOrder') }}</el-button>
          <el-button size="small" @click="showMarkOrderDialog">{{ t('oms.order.detail.btnMarkOrder') }}</el-button>
        </div>
        <div class="operate-button-container" v-show="order.status === 1">
          <el-button size="small" @click="showUpdateReceiverDialog">{{ t('oms.order.detail.btnModifyReceiver') }}</el-button>
          <el-button size="small" @click="showMarkOrderDialog">{{ t('oms.order.detail.btnMarkOrder') }}</el-button>
        </div>
        <div class="operate-button-container" v-show="order.status === 2 || order.status === 3">
          <el-button size="small" @click="showLogisticsDialog">{{ t('oms.order.detail.btnOrderTrack') }}</el-button>
          <el-button size="small" @click="showMarkOrderDialog">{{ t('oms.order.detail.btnMarkOrder') }}</el-button>
        </div>
        <div class="operate-button-container" v-show="order.status === 4">
          <el-button size="small" @click="handleDeleteOrder">{{ t('oms.order.detail.btnDeleteOrder') }}</el-button>
          <el-button size="small" @click="showMarkOrderDialog">{{ t('oms.order.detail.btnMarkOrder') }}</el-button>
        </div>
      </div>
      <div style="margin-top: 20px">
        <svg-icon icon-class="marker" style="color: #606266"></svg-icon>
        <span class="font-small">{{ t('oms.detail.basicInfo') }}</span>
      </div>
      <div class="table-layout">
        <el-row>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.order.list.orderSn') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.deliverySn') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.order.list.userAccount') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.order.list.payType') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.order.list.sourceType') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.orderType') }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ order.orderSn }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ t('oms.detail.cellNoData') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ order.memberUsername }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ formatPayType(order.payType) }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ formatSourceType(order.sourceType) }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ formatOrderType(order.orderType) }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.deliveryMethod') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.deliverySnTitle') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.autoConfirmDay') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.integration') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.growth') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell-title">{{ t('oms.detail.promotionInfo') }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ formatNull(order.deliveryCompany) }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ formatNull(order.deliverySn) }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ order.autoConfirmDay }}{{ t('oms.orderSetting.days') }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ order.integration }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">{{ order.growth }}</el-col>
          <el-col :xs="24" :sm="8" :md="4" class="table-cell">
            <el-popover placement="top-start" :title="t('oms.detail.promotionInfo')" width="200" trigger="hover" :content="order.promotionInfo">
              <template v-slot:reference>
                <span>{{ formatLongText(order.promotionInfo) }}</span>
              </template>
            </el-popover>
          </el-col>
        </el-row>
      </div>
      <div style="margin-top: 20px">
        <svg-icon icon-class="marker" style="color: #606266"></svg-icon>
        <span class="font-small">{{ t('oms.order.detail.receiverInfo') }}</span>
      </div>
      <div class="table-layout">
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.receiverName') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.receiverPhone') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.receiverPostCode') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.receiverAddress') }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">{{ order.receiverName }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">{{ order.receiverPhone }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">{{ order.receiverPostCode }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">{{ formatAddress(order) }}</el-col>
        </el-row>
      </div>
      <div style="margin-top: 20px">
        <svg-icon icon-class="marker" style="color: #606266"></svg-icon>
        <span class="font-small">{{ t('oms.order.detail.productInfo') }}</span>
      </div>
      <el-table ref="orderItemTable" :data="order.orderItemList" style="width: 100%;margin-top: 20px" border>
        <el-table-column :label="t('oms.order.detail.productPic')" width="120" align="center">
          <template v-slot="scope">
            <img :src="scope.row.productPic" style="height: 80px" :alt="scope.row.productName || t('imageAlt.productImage')">
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.productName')" align="center">
          <template v-slot="scope">
            <p>{{ scope.row.productName }}</p>
            <p>{{ t('product.brand') }}{{ scope.row.productBrand }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.priceArtNo')" width="160" align="center">
          <template v-slot="scope">
            <p>{{ t('oms.price') }}{{ scope.row.productPrice }}</p>
            <p>{{ t('product.sn') }}{{ scope.row.productSn }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.productAttr')" width="160" align="center">
          <template v-slot="scope">
            {{ formatProductAttr(scope.row.productAttr) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.quantity')" width="120" align="center">
          <template v-slot="scope">
            {{ scope.row.productQuantity }}
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.subtotal')" width="120" align="center">
          <template v-slot="scope">
            ￥{{ scope.row.productPrice * scope.row.productQuantity }}
          </template>
        </el-table-column>
      </el-table>
      <div style="float: right;margin: 20px">
        {{ t('oms.order.detail.total') }}：<span class="color-danger">￥{{ order.totalAmount }}</span>
      </div>
      <div style="margin-top: 60px">
        <svg-icon icon-class="marker" style="color: #606266"></svg-icon>
        <span class="font-small">{{ t('oms.order.detail.feeInfo') }}</span>
      </div>
      <div class="table-layout">
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.productTotal') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.freight') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.coupon') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.integrationDeduct') }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">￥{{ order.totalAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">￥{{ order.freightAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">-￥{{ order.couponAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">-￥{{ order.integrationAmount }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.promotionDiscount') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.discountAmount') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.orderTotalAmount') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.payAmount') }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">-￥{{ order.promotionAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">-￥{{ order.discountAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">
            <span class="color-danger">￥{{ order.totalAmount + order.freightAmount }}</span>
          </el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">
            <span class="color-danger">￥{{ order.payAmount + order.freightAmount - order.discountAmount }}</span>
          </el-col>
        </el-row>
      </div>
      <div style="margin-top: 20px">
        <svg-icon icon-class="marker" style="color: #606266"></svg-icon>
        <span class="font-small">{{ t('oms.order.detail.operationInfo') }}</span>
      </div>
      <el-table style="margin-top: 20px;width: 100%" ref="orderHistoryTable" :data="order.historyList" border>
        <el-table-column :label="t('oms.order.detail.operator')" width="120" align="center">
          <template v-slot="scope">
            {{ scope.row.operateMan }}
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.operateTime')" width="160" align="center">
          <template v-slot="scope">
            {{ formatDateTime(scope.row.createTime) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.orderStatus')" width="120" align="center">
          <template v-slot="scope">
            {{ formatStatus(scope.row.orderStatus) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.payStatus')" width="120" align="center">
          <template v-slot="scope">
            {{ formatPayStatus(scope.row.orderStatus) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.deliverStatus')" width="120" align="center">
          <template v-slot="scope">
            {{ formatDeliverStatus(scope.row.orderStatus) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('oms.order.detail.note')" align="center">
          <template v-slot="scope">
            {{ scope.row.note }}
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog class="responsive-dialog" class="order-dialog" :title="t('oms.order.detail.dialogModifyReceiver')" v-model="receiverDialogVisible" width="min(600px, calc(100vw - 32px))">
      <el-form :model="receiverInfo" ref="receiverInfoForm" label-width="150px">
        <el-form-item :label="t('oms.order.detail.labelReceiverName')">
          <el-input v-model="receiverInfo.receiverName" class="receiver-input"></el-input>
        </el-form-item>
        <el-form-item :label="t('oms.order.detail.labelReceiverPhone')">
          <el-input v-model="receiverInfo.receiverPhone" class="receiver-input">
          </el-input>
        </el-form-item>
        <el-form-item :label="t('oms.order.detail.labelReceiverPostCode')">
          <el-input v-model="receiverInfo.receiverPostCode" class="receiver-input">
          </el-input>
        </el-form-item>
        <el-form-item :label="t('oms.order.detail.labelReceiverRegion')">
          <el-cascader v-model="selectedRegions" :options="(pcaTextArr as CascaderOption[])"
            @change="onSelectRegionChange"  :placeholder="t('oms.order.detail.placeholderSelectRegion')"></el-cascader>
        </el-form-item>
        <el-form-item :label="t('oms.order.detail.labelReceiverDetailAddress')">
          <el-input v-model="receiverInfo.receiverDetailAddress" type="textarea" :rows="3">
          </el-input>
        </el-form-item>
      </el-form>
      <template v-slot:footer>
        <span class="dialog-footer">
          <el-button @click="receiverDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleUpdateReceiverInfo">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
    <el-dialog class="responsive-dialog" class="order-dialog" :title="t('oms.order.detail.dialogModifyMoney')" v-model="moneyDialogVisible" width="min(600px, calc(100vw - 32px))">
      <div class="table-layout">
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.productTotal') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.freight') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.coupon') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.integrationDeduct') }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">￥{{ order.totalAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">
            <el-input v-model.number="moneyInfo.freightAmount" size="small"><template
                v-slot:prepend>￥</template></el-input>
          </el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">-￥{{ order.couponAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">-￥{{ order.integrationAmount }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.promotionDiscount') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.discountAmount') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.orderTotalAmount') }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell-title">{{ t('oms.order.detail.payAmount') }}</el-col>
        </el-row>
        <el-row>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">-￥{{ order.promotionAmount }}</el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">
            <el-input v-model.number="moneyInfo.discountAmount" size="small"><template
                v-slot:prepend>-￥</template></el-input>
          </el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">
            <span class="color-danger">￥{{ order.totalAmount + moneyInfo.freightAmount }}</span>
          </el-col>
          <el-col :xs="12" :sm="6" :span="6" class="table-cell">
            <span class="color-danger">￥{{ order.payAmount + moneyInfo.freightAmount - moneyInfo.discountAmount
            }}</span>
          </el-col>
        </el-row>
      </div>
      <template v-slot:footer>
        <span class="dialog-footer">
          <el-button @click="moneyDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleUpdateMoneyInfo">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
    <el-dialog class="responsive-dialog" class="order-dialog" :title="t('oms.order.detail.dialogCloseOrder')" v-model="closeDialogVisible" width="min(600px, calc(100vw - 32px))">
      <el-form :model="closeInfo" label-width="150px">
        <el-form-item :label="t('oms.order.detail.labelOperationNote')">
          <el-input v-model="closeInfo.note" type="textarea" :rows="3">
          </el-input>
        </el-form-item>
      </el-form>
      <template v-slot:footer>
        <span class="dialog-footer">
          <el-button @click="closeDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleCloseOrder">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
    <el-dialog class="responsive-dialog" class="order-dialog" :title="t('oms.order.detail.dialogMarkOrder')" v-model="markOrderDialogVisible" width="min(600px, calc(100vw - 32px))">
      <el-form :model="markInfo" label-width="150px">
        <el-form-item :label="t('oms.order.detail.labelOperationNote')">
          <el-input v-model="markInfo.note" type="textarea" :rows="3">
          </el-input>
        </el-form-item>
      </el-form>
      <template v-slot:footer>
        <span class="dialog-footer">
          <el-button @click="markOrderDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleMarkOrder">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
    <logistics-dialog v-model="logisticsDialogVisible"></logistics-dialog>
  </div>
</template>

<style scoped>
.detail-container {
  width: 100%;
  max-width: 1440px;
  box-sizing: border-box;
  padding: 20px;
  margin: 20px auto;
}

.receiver-input {
  width: 200px;
}

.operate-container {
  background: #F2F6FC;
  min-height: 80px;
  height: auto;
  margin: -20px -20px 0;
  line-height: normal;
  padding: 12px;
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
}

.operate-button-container {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-left: auto;
  margin-right: 0;
  float: none;
}

.table-layout {
  margin-top: 20px;
  border-left: 1px solid #DCDFE6;
  border-top: 1px solid #DCDFE6;
}

.table-cell {
  min-height: 60px;
  height: auto;
  line-height: 1.5;
  border-right: 1px solid #DCDFE6;
  border-bottom: 1px solid #DCDFE6;
  padding: 10px;
  font-size: 14px;
  color: #606266;
  text-align: center;
  overflow-wrap: anywhere;
}

.table-cell-title {
  border-right: 1px solid #DCDFE6;
  border-bottom: 1px solid #DCDFE6;
  padding: 10px;
  background: #F2F6FC;
  text-align: center;
  font-size: 14px;
  color: #303133;
}
@media (max-width: 768px) {
  .detail-container {
    padding: 12px;
    margin: 0;
  }

  .receiver-input {
    width: 100%;
    max-width: 100%;
  }

  .operate-container {
    margin: -12px -12px 0;
    align-items: flex-start;
  }

  .operate-button-container {
    width: 100%;
    margin-left: 0;
  }

  .operate-button-container :deep(.el-button) {
    margin-left: 0;
  }

  :deep(.order-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.order-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.order-dialog .el-form-item__content) {
    margin-left: 0 !important;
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
