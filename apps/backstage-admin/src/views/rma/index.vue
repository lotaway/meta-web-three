<script setup lang="ts">
import { Search, Plus, View, Check, Edit, Close } from '@element-plus/icons-vue'
import { formatDateTime } from '@/utils/datetime'
import type { RmaOrder } from '@/apis/rma'
import RmaFormDialog from './RmaFormDialog.vue'
import RmaDetailDialog from './RmaDetailDialog.vue'
import RmaInspectionDialog from './RmaInspectionDialog.vue'
import RmaDispositionDialog from './RmaDispositionDialog.vue'
import { useRmaManagement } from './useRmaManagement'

const {
  t,
  listQuery,
  list,
  listLoading,
  total,
  dialogVisible,
  dialogTitle,
  dialogLoading,
  detailVisible,
  detailLoading,
  detailData,
  inspectionVisible,
  dispositionVisible,
  actionLoading,
  statusOptions,
  handleSearch,
  handleReset,
  handlePageChange,
  handleSizeChange,
  handleAdd,
  handleSubmit,
  handleView,
  handleSubmitInspection,
  handleRecordInspection,
  submitInspection,
  handleMakeDisposition,
  submitDisposition,
  handleExecuteDisposition,
  handleCancel,
  getStatusType,
  getStatusLabel,
  formatAmount,
  RMA_STATUS
} = useRmaManagement()
</script>

<template>
  <div class="rma-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('rma.rmaNo')">
          <el-input v-model="listQuery.rmaNo" :placeholder="t('common.placeholderSuffix') + t('rma.rmaNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.orderNo')">
          <el-input v-model="listQuery.orderNo" :placeholder="t('common.placeholderSuffix') + t('rma.orderNo')" clearable />
        </el-form-item>
        <el-form-item :label="t('rma.status')">
          <el-select v-model="listQuery.status" :placeholder="t('common.selectPlaceholder')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('rma.createRma') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column :label="t('rma.rmaNo')" prop="rmaNo" min-width="140" />
        <el-table-column :label="t('rma.orderNo')" prop="orderNo" min-width="140" />
        <el-table-column :label="t('rma.returnType')" min-width="100">
          <template #default="{ row }">
            {{ t(`rma.returnType${row.returnType}`) || row.returnType || '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.customerName')" prop="customerName" min-width="120" />
        <el-table-column :label="t('rma.status')" min-width="130">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.totalQuantity')" min-width="90">
          <template #default="{ row }">
            {{ row.totalQuantity ?? '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('rma.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="300" fixed="right">
          <template #default="{ row }">
            <el-button type="primary" size="small" :icon="View" @click="handleView(row as RmaOrder)">
              {{ t('common.detail') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING"
              type="warning"
              size="small"
              :icon="Check"
              :loading="actionLoading" @click="handleSubmitInspection(row as RmaOrder)"
            >
              {{ t('rma.submitInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="primary"
              size="small"
              :icon="Edit"
              @click="handleRecordInspection(row as RmaOrder)"
            >
              {{ t('rma.recordInspection') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.INSPECTED"
              type="warning"
              size="small"
              :icon="Edit"
              @click="handleMakeDisposition(row as RmaOrder)"
            >
              {{ t('rma.makeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.AWAITING_DISPOSITION"
              type="success"
              size="small"
              :icon="Check"
              :loading="actionLoading" @click="handleExecuteDisposition(row as RmaOrder)"
            >
              {{ t('rma.executeDisposition') }}
            </el-button>
            <el-button
              v-if="row.status === RMA_STATUS.PENDING || row.status === RMA_STATUS.AWAITING_INSPECTION"
              type="danger"
              size="small"
              :icon="Close"
              :loading="actionLoading" @click="handleCancel(row as RmaOrder)"
            >
              {{ t('rma.cancelRma') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination
        v-model:current-page="listQuery.pageNum"
        v-model:page-size="listQuery.pageSize"
        :total="total"
        :page-sizes="[10, 20, 50, 100]"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="handlePageChange"
        @size-change="handleSizeChange"
      />
    </el-card>

    <RmaFormDialog
      v-model:visible="dialogVisible"
      :title="dialogTitle"
      :loading="dialogLoading"
      @submit="handleSubmit"
    />

    <RmaDetailDialog
      v-model:visible="detailVisible"
      :detail-data="detailData"
      v-loading="detailLoading"
    />

    <RmaInspectionDialog
      v-model:visible="inspectionVisible"
      :loading="dialogLoading"
      @submit="submitInspection"
    />

    <RmaDispositionDialog
      v-model:visible="dispositionVisible"
      :loading="dialogLoading"
      @submit="submitDisposition"
    />
  </div>
</template>

<style scoped src="./index.scss"></style>
