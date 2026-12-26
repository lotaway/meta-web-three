<script setup lang="ts"><script setup lang="ts">
import { Search, Plus, Refresh, Edit, Delete, Check, Close, Money, Warning, CircleCheck, CircleClose } from '@element-plus/icons-vue'
import type { SettlementOrder } from '@/apis/settlement'
import { formatDateTime, formatNumber } from '@/utils/format'
import { t } from '@/locales'
import { useSettlementManagement } from './useSettlementManagement'

const {
  listQuery,
  list,
  total,
  listLoading,
  activeTab,
  detailLoading,
  currentSettlement,
  dialogVisible,
  dialogLoading,
  dialogTitle,
  formData,
  statusOptions,
  buildSettlementQuery,
  getList,
  handleSearch,
  handleReset,
  handleView,
  handleAdd,
  handleSubmit,
  handleConfirm,
  handleProcess,
  handleComplete,
  handleFail,
  handleCancel,
  handleRefund,
  handleBack,
  getStatusType,
  getStatusText
} = useSettlementManagement()
</script>

<template>
  <div class="settlement-container">
    <el-card v-if="activeTab === 'list'" class="settlement-card">
      <template #header>
        <div class="card-header">
          <span>{{ t('settlement.title') }}</span>
          <el-button type="primary" :icon="Plus" @click="handleAdd">
            {{ t('common.create') }}
          </el-button>
        </div>
      </template>

      <!-- Search Form -->
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('settlement.status')">
          <el-select v-model="listQuery.status" :placeholder="t('common.select')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="t(item.label)" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('settlement.merchantId')">
          <el-input v-model="listQuery.merchantId" :placeholder="t('settlement.merchantId')" clearable />
        </el-form-item>
        <el-form-item :label="t('settlement.dateRange')">
          <el-date-picker
            v-model="listQuery.startDate"
            type="datetime"
            :placeholder="t('common.startDate')"
            value-format="YYYY-MM-DD HH:mm:ss"
          />
          <span class="date-separator">-</span>
          <el-date-picker
            v-model="listQuery.endDate"
            type="datetime"
            :placeholder="t('common.endDate')"
            value-format="YYYY-MM-DD HH:mm:ss"
          />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>

      <!-- Table -->
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="id" label="ID" width="80" />
        <el-table-column prop="settlementNo" :label="t('settlement.settlementNo')" width="180" />
        <el-table-column prop="orderNo" :label="t('settlement.orderNo')" width="180" />
        <el-table-column prop="merchantName" :label="t('settlement.merchantName')" width="150" />
        <el-table-column prop="orderAmount" :label="t('settlement.orderAmount')" width="120">
          <template #default="{ row }">
            {{ formatNumber(row.orderAmount) }}
          </template>
        </el-table-column>
        <el-table-column prop="settlementAmount" :label="t('settlement.settlementAmount')" width="120">
          <template #default="{ row }">
            {{ formatNumber(row.settlementAmount) }}
          </template>
        </el-table-column>
        <el-table-column prop="commissionAmount" :label="t('settlement.commissionAmount')" width="120">
          <template #default="{ row }">
            {{ formatNumber(row.commissionAmount) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" :label="t('settlement.status')" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ getStatusText(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createdAt" :label="t('settlement.createdAt')" width="160">
          <template #default="{ row }">
            {{ formatDateTime(row.createdAt) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.operate')" width="200" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row as SettlementOrder)">
              {{ t('common.view') }}
            </el-button>
            <el-button v-if="row.status === 'PENDING'" link type="primary" size="small" @click="handleConfirm(row as SettlementOrder)">
              {{ t('settlement.confirm') }}
            </el-button>
            <el-button v-if="row.status === 'CONFIRMED'" link type="warning" size="small" @click="handleProcess(row as SettlementOrder)">
              {{ t('settlement.process') }}
            </el-button>
            <el-button v-if="row.status === 'PROCESSING'" link type="success" size="small" @click="handleComplete(row as SettlementOrder)">
              {{ t('settlement.complete') }}
            </el-button>
            <el-button v-if="row.status === 'PROCESSING'" link type="danger" size="small" @click="handleFail(row as SettlementOrder)">
              {{ t('settlement.fail') }}
            </el-button>
            <el-button v-if="row.status === 'PENDING' || row.status === 'CONFIRMED'" link type="danger" size="small" @click="handleCancel(row as SettlementOrder)">
              {{ t('settlement.cancel') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>

      <!-- Pagination -->
      <div class="pagination-container">
        <el-pagination
          v-model:current-page="listQuery.pageNum"
          v-model:page-size="listQuery.pageSize"
          :page-sizes="[10, 20, 50, 100]"
          :total="total"
          layout="total, sizes, prev, pager, next, jumper"
          @size-change="getList"
          @current-change="getList"
        />
      </div>
    </el-card>

    <!-- Detail Card -->
    <el-card v-if="activeTab === 'detail'" class="detail-card">
      <template #header>
        <div class="card-header">
          <span>{{ t('settlement.detail') }}</span>
          <el-button @click="handleBack">{{ t('common.back') }}</el-button>
        </div>
      </template>

      <el-descriptions v-loading="detailLoading" :column="2" border>
        <el-descriptions-item :label="t('settlement.id')">
          {{ currentSettlement?.id }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.settlementNo')">
          {{ currentSettlement?.settlementNo }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.orderNo')">
          {{ currentSettlement?.orderNo }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.merchantName')">
          {{ currentSettlement?.merchantName }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.orderAmount')">
          {{ formatNumber(currentSettlement?.orderAmount || 0) }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.settlementAmount')">
          {{ formatNumber(currentSettlement?.settlementAmount || 0) }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.commissionAmount')">
          {{ formatNumber(currentSettlement?.commissionAmount || 0) }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.refundAmount')">
          {{ formatNumber(currentSettlement?.refundAmount || 0) }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.status')">
          <el-tag :type="getStatusType(currentSettlement?.status || '')">
            {{ getStatusText(currentSettlement?.status || '') }}
          </el-tag>
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.channel')">
          {{ currentSettlement?.channel || '-' }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.settlementDate')">
          {{ currentSettlement?.settlementDate ? formatDateTime(currentSettlement.settlementDate) : '-' }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.createdAt')">
          {{ formatDateTime(currentSettlement?.createdAt) }}
        </el-descriptions-item>
        <el-descriptions-item :label="t('settlement.updatedAt')" :span="2">
          {{ formatDateTime(currentSettlement?.updatedAt) }}
        </el-descriptions-item>
        <el-descriptions-item v-if="currentSettlement?.description" :label="t('settlement.description')" :span="2">
          {{ currentSettlement.description }}
        </el-descriptions-item>
      </el-descriptions>

      <!-- Actions -->
      <div class="detail-actions">
        <el-button v-if="currentSettlement?.status === 'PENDING'" type="primary" :icon="Check" @click="handleConfirm(currentSettlement)">
          {{ t('settlement.confirm') }}
        </el-button>
        <el-button v-if="currentSettlement?.status === 'CONFIRMED'" type="warning" :icon="Money" @click="handleProcess(currentSettlement)">
          {{ t('settlement.process') }}
        </el-button>
        <el-button v-if="currentSettlement?.status === 'PROCESSING'" type="success" :icon="CircleCheck" @click="handleComplete(currentSettlement)">
          {{ t('settlement.complete') }}
        </el-button>
        <el-button v-if="currentSettlement?.status === 'PROCESSING'" type="danger" :icon="CircleClose" @click="handleFail(currentSettlement)">
          {{ t('settlement.fail') }}
        </el-button>
        <el-button v-if="currentSettlement?.status === 'PENDING' || currentSettlement?.status === 'CONFIRMED'" type="danger" :icon="Close" @click="handleCancel(currentSettlement)">
          {{ t('settlement.cancel') }}
        </el-button>
        <el-button v-if="currentSettlement?.status !== 'COMPLETED' && currentSettlement?.status !== 'CANCELLED'" type="info" :icon="Money" @click="handleRefund(currentSettlement)">
          {{ t('settlement.refund') }}
        </el-button>
      </div>
    </el-card>

    <!-- Create Dialog -->
    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="500px">
      <el-form :model="formData" label-width="120px">
        <el-form-item :label="t('settlement.settlementNo')">
          <el-input v-model="formData.settlementNo" disabled />
        </el-form-item>
        <el-form-item :label="t('settlement.orderNo')" required>
          <el-input v-model="formData.orderNo" :placeholder="t('settlement.orderNo')" />
        </el-form-item>
        <el-form-item :label="t('settlement.merchantId')" required>
          <el-input-number v-model="formData.merchantId" :min="1" />
        </el-form-item>
        <el-form-item :label="t('settlement.merchantName')" required>
          <el-input v-model="formData.merchantName" :placeholder="t('settlement.merchantName')" />
        </el-form-item>
        <el-form-item :label="t('settlement.orderAmount')" required>
          <el-input-number v-model="formData.orderAmount" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('settlement.commissionRate')" required>
          <el-input-number v-model="formData.commissionRate" :min="0" :max="1" :step="0.01" :precision="2" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.settlement-container {
  padding: 20px;
}

.settlement-card,
.detail-card {
  margin-bottom: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.search-form {
  margin-bottom: 20px;
}

.date-separator {
  margin: 0 10px;
}

.pagination-container {
  margin-top: 20px;
  display: flex;
  justify-content: flex-end;
}

.detail-actions {
  margin-top: 20px;
  display: flex;
  gap: 10px;
}
</style>