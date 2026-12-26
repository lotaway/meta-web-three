<script setup lang="ts"><script setup lang="ts">
import { Search, Refresh } from '@element-plus/icons-vue'
import { PAGE_SIZE_OPTIONS } from '@/constants'
import { t } from '@/locales'
import type { UserKYC } from '@/apis/payment'
import { usePaymentManagement } from './usePaymentManagement'

const {
  loading,
  activeTab,
  statistics,
  kycQuery,
  kycList,
  kycTotal,
  cryptoQuery,
  cryptoList,
  cryptoTotal,
  orderQuery,
  orderList,
  orderTotal,
  reviewDialogVisible,
  reviewForm,
  reviewingId,
  kycLevelOptions,
  kycStatusOptions,
  orderStatusOptions,
  orderTypeOptions,
  getKYCStatusTagType,
  getOrderStatusTagType,
  getOrderTypeTagType,
  loadStatistics,
  getKYCList,
  getCryptoList,
  getOrderList,
  handleKYCSearch,
  handleKYCReset,
  handleCryptoSearch,
  handleCryptoReset,
  handleOrderSearch,
  handleOrderReset,
  handleReviewKYC,
  handleReviewSubmit,
  handleTabChange,
  handleKYCPageChange,
  handleCryptoPageChange,
  handleOrderPageChange,
  formatDateTime,
  formatAmount
} = usePaymentManagement()
</script>

<template>
  <div class="payment-container">
    <el-card class="statistics-card">
      <template #header>
        <div class="card-header">
          <span>{{ t('payment.overview') }}</span>
        </div>
      </template>
      <el-row :gutter="20">
        <el-col :span="6">
          <div class="stat-item">
            <div class="stat-label">{{ t('payment.totalKYC') }}</div>
            <div class="stat-value">{{ statistics.totalKYC }}</div>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="stat-item">
            <div class="stat-label">{{ t('payment.pendingKYC') }}</div>
            <div class="stat-value warning">{{ statistics.pendingKYC }}</div>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="stat-item">
            <div class="stat-label">{{ t('payment.totalOrders') }}</div>
            <div class="stat-value">{{ statistics.totalOrders }}</div>
          </div>
        </el-col>
        <el-col :span="6">
          <div class="stat-item">
            <div class="stat-label">{{ t('payment.completedOrders') }}</div>
            <div class="stat-value success">{{ statistics.completedOrders }}</div>
          </div>
        </el-col>
      </el-row>
    </el-card>

    <el-card class="table-card">
      <el-tabs v-model="activeTab" @tab-change="handleTabChange">
        <el-tab-pane :label="t('payment.kycManagement')" name="kyc">
          <div class="toolbar">
            <el-form :inline="true" :model="kycQuery">
              <el-form-item :label="t('payment.userId')">
                <el-input v-model="kycQuery.userId" :placeholder="t('payment.userId')" clearable style="width: 120px" />
              </el-form-item>
              <el-form-item :label="t('payment.level')">
                <el-select v-model="kycQuery.level" :placeholder="t('payment.level')" clearable style="width: 150px">
                  <el-option v-for="item in kycLevelOptions" :key="item.value" :label="item.label" :value="item.value" />
                </el-select>
              </el-form-item>
              <el-form-item :label="t('payment.status')">
                <el-select v-model="kycQuery.status" :placeholder="t('payment.status')" clearable style="width: 120px">
                  <el-option v-for="item in kycStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
                </el-select>
              </el-form-item>
              <el-form-item>
                <el-button type="primary" :icon="Search" @click="handleKYCSearch">{{ t('common.search') }}</el-button>
                <el-button :icon="Refresh" @click="handleKYCReset">{{ t('common.reset') }}</el-button>
              </el-form-item>
            </el-form>
          </div>

          <el-table :data="kycList" v-loading="loading" stripe>
            <el-table-column prop="id" label="ID" width="80" />
            <el-table-column prop="userId" :label="t('payment.userId')" width="100" />
            <el-table-column prop="realName" :label="t('payment.realName')" width="120" />
            <el-table-column prop="level" :label="t('payment.level')" width="100" />
            <el-table-column :label="t('payment.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="getKYCStatusTagType(row.status)">{{ row.status }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="country" :label="t('payment.country')" width="100" />
            <el-table-column prop="submittedAt" :label="t('payment.submittedAt')" width="160">
              <template #default="{ row }">
                {{ formatDateTime(row.submittedAt) }}
              </template>
            </el-table-column>
            <el-table-column prop="reviewedAt" :label="t('payment.reviewedAt')" width="160">
              <template #default="{ row }">
                {{ formatDateTime(row.reviewedAt) }}
              </template>
            </el-table-column>
            <el-table-column :label="t('common.actions')" width="150" fixed="right">
              <template #default="{ row }">
                <el-button v-if="row.status === 'PENDING'" type="primary" size="small" @click="handleReviewKYC(row as UserKYC)">
                  {{ t('payment.review') }}
                </el-button>
                <el-button type="info" size="small" @click="handleViewKYC(row as UserKYC)">
                  {{ t('common.view') }}
                </el-button>
              </template>
            </el-table-column>
          </el-table>

          <div class="pagination">
            <el-pagination
              :current-page="kycQuery.pageNum"
              :page-size="kycQuery.pageSize"
              :page-size-options="PAGE_SIZE_OPTIONS"
              :total="kycTotal"
              layout="total, sizes, prev, pager, next"
              @size-change="(size: number) => { kycQuery.pageSize = size; getKYCList() }"
              @current-change="handleKYCPageChange"
            />
          </div>
        </el-tab-pane>

        <el-tab-pane :label="t('payment.cryptoPrice')" name="crypto">
          <div class="toolbar">
            <el-form :inline="true" :model="cryptoQuery">
              <el-form-item :label="t('payment.symbol')">
                <el-input v-model="cryptoQuery.symbol" :placeholder="t('payment.symbol')" clearable style="width: 120px" />
              </el-form-item>
              <el-form-item :label="t('payment.baseCurrency')">
                <el-input v-model="cryptoQuery.baseCurrency" :placeholder="t('payment.baseCurrency')" clearable style="width: 100px" />
              </el-form-item>
              <el-form-item :label="t('payment.quoteCurrency')">
                <el-input v-model="cryptoQuery.quoteCurrency" :placeholder="t('payment.quoteCurrency')" clearable style="width: 100px" />
              </el-form-item>
              <el-form-item :label="t('payment.source')">
                <el-input v-model="cryptoQuery.source" :placeholder="t('payment.source')" clearable style="width: 100px" />
              </el-form-item>
              <el-form-item>
                <el-button type="primary" :icon="Search" @click="handleCryptoSearch">{{ t('common.search') }}</el-button>
                <el-button :icon="Refresh" @click="handleCryptoReset">{{ t('common.reset') }}</el-button>
              </el-form-item>
            </el-form>
          </div>

          <el-table :data="cryptoList" v-loading="loading" stripe>
            <el-table-column prop="id" label="ID" width="80" />
            <el-table-column prop="symbol" :label="t('payment.symbol')" width="120" />
            <el-table-column prop="baseCurrency" :label="t('payment.baseCurrency')" width="100" />
            <el-table-column prop="quoteCurrency" :label="t('payment.quoteCurrency')" width="100" />
            <el-table-column prop="price" :label="t('payment.price')" width="150">
              <template #default="{ row }">
                {{ formatAmount(row.price) }}
              </template>
            </el-table-column>
            <el-table-column prop="bidPrice" :label="t('payment.bidPrice')" width="120">
              <template #default="{ row }">
                {{ formatAmount(row.bidPrice) }}
              </template>
            </el-table-column>
            <el-table-column prop="askPrice" :label="t('payment.askPrice')" width="120">
              <template #default="{ row }">
                {{ formatAmount(row.askPrice) }}
              </template>
            </el-table-column>
            <el-table-column prop="changePercent24h" :label="t('payment.change24h')" width="100">
              <template #default="{ row }">
                <span :class="row.changePercent24h >= 0 ? 'positive' : 'negative'">
                  {{ formatAmount(row.changePercent24h) }}%
                </span>
              </template>
            </el-table-column>
            <el-table-column prop="source" :label="t('payment.source')" width="100" />
            <el-table-column prop="timestamp" :label="t('payment.timestamp')" width="160">
              <template #default="{ row }">
                {{ formatDateTime(row.timestamp) }}
              </template>
            </el-table-column>
          </el-table>

          <div class="pagination">
            <el-pagination
              :current-page="cryptoQuery.pageNum"
              :page-size="cryptoQuery.pageSize"
              :page-size-options="PAGE_SIZE_OPTIONS"
              :total="cryptoTotal"
              layout="total, sizes, prev, pager, next"
              @size-change="(size: number) => { cryptoQuery.pageSize = size; getCryptoList() }"
              @current-change="handleCryptoPageChange"
            />
          </div>
        </el-tab-pane>

        <el-tab-pane :label="t('payment.exchangeOrders')" name="orders">
          <div class="toolbar">
            <el-form :inline="true" :model="orderQuery">
              <el-form-item :label="t('payment.userId')">
                <el-input v-model="orderQuery.userId" :placeholder="t('payment.userId')" clearable style="width: 120px" />
              </el-form-item>
              <el-form-item :label="t('payment.orderNo')">
                <el-input v-model="orderQuery.orderNo" :placeholder="t('payment.orderNo')" clearable style="width: 150px" />
              </el-form-item>
              <el-form-item :label="t('payment.orderType')">
                <el-select v-model="orderQuery.orderType" :placeholder="t('payment.orderType')" clearable style="width: 130px">
                  <el-option v-for="item in orderTypeOptions" :key="item.value" :label="item.label" :value="item.value" />
                </el-select>
              </el-form-item>
              <el-form-item :label="t('payment.status')">
                <el-select v-model="orderQuery.status" :placeholder="t('payment.status')" clearable style="width: 120px">
                  <el-option v-for="item in orderStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
                </el-select>
              </el-form-item>
              <el-form-item>
                <el-button type="primary" :icon="Search" @click="handleOrderSearch">{{ t('common.search') }}</el-button>
                <el-button :icon="Refresh" @click="handleOrderReset">{{ t('common.reset') }}</el-button>
              </el-form-item>
            </el-form>
          </div>

          <el-table :data="orderList" v-loading="loading" stripe>
            <el-table-column prop="id" label="ID" width="80" />
            <el-table-column prop="orderNo" :label="t('payment.orderNo')" width="180" />
            <el-table-column prop="userId" :label="t('payment.userId')" width="100" />
            <el-table-column :label="t('payment.orderType')" width="120">
              <template #default="{ row }">
                <el-tag :type="getOrderTypeTagType(row.orderType)">{{ row.orderType }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column :label="t('payment.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="getOrderStatusTagType(row.status)">{{ row.status }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="fiatCurrency" :label="t('payment.fiatCurrency')" width="100" />
            <el-table-column prop="fiatAmount" :label="t('payment.fiatAmount')" width="120">
              <template #default="{ row }">
                {{ formatAmount(row.fiatAmount) }}
              </template>
            </el-table-column>
            <el-table-column prop="cryptoCurrency" :label="t('payment.cryptoCurrency')" width="120" />
            <el-table-column prop="cryptoAmount" :label="t('payment.cryptoAmount')" width="120">
              <template #default="{ row }">
                {{ formatAmount(row.cryptoAmount, 6) }}
              </template>
            </el-table-column>
            <el-table-column prop="paymentMethod" :label="t('payment.paymentMethod')" width="120" />
            <el-table-column prop="createdAt" :label="t('payment.createdAt')" width="160">
              <template #default="{ row }">
                {{ formatDateTime(row.createdAt) }}
              </template>
            </el-table-column>
          </el-table>

          <div class="pagination">
            <el-pagination
              :current-page="orderQuery.pageNum"
              :page-size="orderQuery.pageSize"
              :page-size-options="PAGE_SIZE_OPTIONS"
              :total="orderTotal"
              layout="total, sizes, prev, pager, next"
              @size-change="(size: number) => { orderQuery.pageSize = size; getOrderList() }"
              @current-change="handleOrderPageChange"
            />
          </div>
        </el-tab-pane>
      </el-tabs>
    </el-card>

    <el-dialog v-model="reviewDialogVisible" :title="t('payment.reviewKYC')" width="500px">
      <el-form :model="reviewForm" label-width="100px">
        <el-form-item :label="t('payment.reviewStatus')">
          <el-select v-model="reviewForm.status" style="width: 100%">
            <el-option label="Approve" value="APPROVED" />
            <el-option label="Reject" value="REJECTED" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('payment.reviewerId')">
          <el-input v-model="reviewForm.reviewerId" :placeholder="t('payment.reviewerId')" />
        </el-form-item>
        <el-form-item :label="t('payment.reviewNotes')">
          <el-input v-model="reviewForm.reviewNotes" type="textarea" :rows="3" :placeholder="t('payment.reviewNotes')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="reviewDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="handleReviewSubmit">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.payment-container {
  padding: 20px;
}

.statistics-card {
  margin-bottom: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.stat-item {
  text-align: center;
  padding: 10px;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-bottom: 8px;
}

.stat-value {
  font-size: 24px;
  font-weight: bold;
  color: #303133;
}

.stat-value.warning {
  color: #e6a23c;
}

.stat-value.success {
  color: #67c23a;
}

.table-card {
  margin-top: 20px;
}

.toolbar {
  margin-bottom: 20px;
}

.pagination {
  margin-top: 20px;
  display: flex;
  justify-content: flex-end;
}

.positive {
  color: #67c23a;
}

.negative {
  color: #f56c6c;
}
</style>