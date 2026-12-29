<script setup lang="ts">
import { Search, Plus, Refresh } from '@element-plus/icons-vue'
import type { GroupBuyActivity } from '@/apis/groupBuying'
import { PAGE_SIZE_OPTIONS } from '@/constants'
import { useGroupBuyingManagement } from './useGroupBuyingManagement'

const {
  t,
  loading,
  statisticsLoading,
  dialogLoading,
  actionLoadingId,
  activeTab,
  statistics,
  query,
  activityList,
  activityTotal,
  teamQuery,
  teamList,
  teamTotal,
  teamLoading,
  orderQuery,
  orderList,
  orderTotal,
  orderLoading,
  dialogVisible,
  dialogTitle,
  activityForm,
  activityFormRef,
  statusOptions,
  activityRules,
  handleSearch,
  handleReset,
  handlePageChange,
  handleSizeChange,
  handleAdd,
  handleEdit,
  handleSubmit,
  handleDelete,
  handleRefresh,
  handleTabChange,
  getStatusTagType,
  getStatusText,
  getTeamStatusTagType,
  getOrderStatusTagType,
  getTeamStatusText,
  getOrderStatusText,
  handleTeamPageChange,
  handleTeamSizeChange,
  handleOrderPageChange,
  handleOrderSizeChange
} = useGroupBuyingManagement()
</script>

<template>
  <div class="group-buying-container">

    <el-row :gutter="20" class="statistics-row" v-loading="statisticsLoading">
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.totalActivities }}</div>
          <div class="stat-label">{{ t('groupBuying.totalActivities') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card active">
          <div class="stat-value">{{ statistics.activeActivities }}</div>
          <div class="stat-label">{{ t('groupBuying.activeActivities') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.totalTeams }}</div>
          <div class="stat-label">{{ t('groupBuying.totalTeams') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.successTeams }}</div>
          <div class="stat-label">{{ t('groupBuying.successTeams') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="4" :span="4">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.totalOrders }}</div>
          <div class="stat-label">{{ t('groupBuying.totalOrders') }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-tabs v-model="activeTab" @tab-change="handleTabChange">
      <el-tab-pane :label="t('groupBuying.activities')" name="activities">

        <el-card class="search-card">
          <el-form :inline="true" :model="query">
            <el-form-item :label="t('groupBuying.activityName')">
              <el-input v-model="query.activityName" :placeholder="t('groupBuying.activityNamePlaceholder')" clearable />
            </el-form-item>
            <el-form-item :label="t('groupBuying.status')">
              <el-select v-model="query.status" :placeholder="t('groupBuying.statusPlaceholder')" clearable>
                <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item>
              <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
              <el-button :icon="Refresh" @click="handleReset">{{ t('common.reset') }}</el-button>
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="table-card">
          <div class="table-header">
            <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('common.add') }}</el-button>
            <el-button :icon="Refresh" @click="handleRefresh">{{ t('common.refresh') }}</el-button>
          </div>
          <el-table v-loading="loading" :data="activityList" stripe>
            <el-table-column prop="id" :label="t('groupBuying.id')" width="80" />
            <el-table-column prop="activityName" :label="t('groupBuying.activityName')" min-width="150" />
            <el-table-column prop="productName" :label="t('groupBuying.productName')" min-width="120" />
            <el-table-column prop="singlePrice" :label="t('groupBuying.singlePrice')" width="100">
              <template #default="{ row }">
                ¥{{ row.singlePrice }}
              </template>
            </el-table-column>
            <el-table-column prop="groupPrice" :label="t('groupBuying.groupPrice')" width="100">
              <template #default="{ row }">
                ¥{{ row.groupPrice }}
              </template>
            </el-table-column>
            <el-table-column prop="requiredQuantity" :label="t('groupBuying.requiredQuantity')" width="120" />
            <el-table-column prop="currentQuantity" :label="t('groupBuying.currentQuantity')" width="120" />
            <el-table-column prop="status" :label="t('groupBuying.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusTagType(row.status)">
                  {{ getStatusText(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="startTime" :label="t('groupBuying.startTime')" width="160">
              <template #default="{ row }">
                {{ row.startTime ? row.startTime.replace('T', ' ') : '-' }}
              </template>
            </el-table-column>
            <el-table-column prop="endTime" :label="t('groupBuying.endTime')" width="160">
              <template #default="{ row }">
                {{ row.endTime ? row.endTime.replace('T', ' ') : '-' }}
              </template>
            </el-table-column>
            <el-table-column :label="t('common.actions')" width="150" fixed="right">
              <template #default="{ row }">
                <el-button link type="primary" size="small" :disabled="actionLoadingId !== null" @click="handleEdit(row as GroupBuyActivity)">{{ t('common.edit') }}</el-button>
                <el-button link type="danger" size="small" :loading="actionLoadingId === row.id" @click="handleDelete(row as GroupBuyActivity)">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
          <el-pagination
            v-model:current-page="query.pageNum"
            v-model:page-size="query.pageSize"
            :page-sizes="PAGE_SIZE_OPTIONS"
            :total="activityTotal"
            layout="total, sizes, prev, pager, next, jumper"
            @size-change="handleSizeChange"
            @current-change="handlePageChange"
            class="pagination"
          />
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('groupBuying.teams')" name="teams">
        <el-card class="table-card">
          <div class="table-header">
            <span>{{ t('groupBuying.teams') }}</span>
            <el-button :icon="Refresh" @click="handleRefresh">{{ t('common.refresh') }}</el-button>
          </div>
          <el-table v-loading="teamLoading" :data="teamList" stripe>
            <el-table-column prop="teamNo" :label="t('groupBuying.teamNo')" min-width="160" />
            <el-table-column prop="activityId" :label="t('groupBuying.activityId')" width="110" />
            <el-table-column prop="leaderId" :label="t('groupBuying.leaderId')" width="110" />
            <el-table-column :label="t('groupBuying.teamProgress')" width="130">
              <template #default="{ row }">{{ row.currentQuantity }} / {{ row.requiredQuantity }}</template>
            </el-table-column>
            <el-table-column prop="status" :label="t('groupBuying.status')" width="120">
              <template #default="{ row }">
                <el-tag :type="getTeamStatusTagType(row.status)">{{ getTeamStatusText(row.status) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="orderId" :label="t('groupBuying.orderId')" width="110" />
            <el-table-column prop="expireTime" :label="t('groupBuying.expireTime')" min-width="170">
              <template #default="{ row }">{{ row.expireTime ? row.expireTime.replace('T', ' ') : '-' }}</template>
            </el-table-column>
            <el-table-column prop="createdAt" :label="t('groupBuying.createdAt')" min-width="170">
              <template #default="{ row }">{{ row.createdAt ? row.createdAt.replace('T', ' ') : '-' }}</template>
            </el-table-column>
          </el-table>
          <el-pagination
            v-model:current-page="teamQuery.pageNum"
            v-model:page-size="teamQuery.pageSize"
            :page-sizes="PAGE_SIZE_OPTIONS"
            :total="teamTotal"
            layout="total, sizes, prev, pager, next, jumper"
            @size-change="handleTeamSizeChange"
            @current-change="handleTeamPageChange"
            class="pagination"
          />
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('groupBuying.orders')" name="orders">
        <el-card class="table-card">
          <div class="table-header">
            <span>{{ t('groupBuying.orders') }}</span>
            <el-button :icon="Refresh" @click="handleRefresh">{{ t('common.refresh') }}</el-button>
          </div>
          <el-table v-loading="orderLoading" :data="orderList" stripe>
            <el-table-column prop="orderNo" :label="t('groupBuying.orderNo')" min-width="170" />
            <el-table-column prop="teamId" :label="t('groupBuying.teamId')" width="100" />
            <el-table-column prop="activityId" :label="t('groupBuying.activityId')" width="110" />
            <el-table-column prop="userId" :label="t('groupBuying.userId')" width="110" />
            <el-table-column prop="productId" :label="t('groupBuying.productId')" width="110" />
            <el-table-column prop="quantity" :label="t('groupBuying.quantity')" width="90" />
            <el-table-column prop="unitPrice" :label="t('groupBuying.unitPrice')" width="110" />
            <el-table-column prop="totalAmount" :label="t('groupBuying.totalAmount')" width="120" />
            <el-table-column :label="t('groupBuying.role')" width="100">
              <template #default="{ row }">
                {{ row.isLeader ? t('groupBuying.leader') : t('groupBuying.member') }}
              </template>
            </el-table-column>
            <el-table-column prop="status" :label="t('groupBuying.status')" width="120">
              <template #default="{ row }">
                <el-tag :type="getOrderStatusTagType(row.status)">{{ getOrderStatusText(row.status) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="createdAt" :label="t('groupBuying.createdAt')" min-width="170">
              <template #default="{ row }">{{ row.createdAt ? row.createdAt.replace('T', ' ') : '-' }}</template>
            </el-table-column>
          </el-table>
          <el-pagination
            v-model:current-page="orderQuery.pageNum"
            v-model:page-size="orderQuery.pageSize"
            :page-sizes="PAGE_SIZE_OPTIONS"
            :total="orderTotal"
            layout="total, sizes, prev, pager, next, jumper"
            @size-change="handleOrderSizeChange"
            @current-change="handleOrderPageChange"
            class="pagination"
          />
        </el-card>
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" v-loading="dialogLoading" width="min(600px, calc(100vw - 32px))">
      <el-form ref="activityFormRef" :model="activityForm" label-width="140px" :rules="activityRules">
        <el-form-item :label="t('groupBuying.activityName')" prop="activityName">
          <el-input v-model="activityForm.activityName" :placeholder="t('groupBuying.activityNamePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.productId')" prop="productId">
          <el-input-number v-model="activityForm.productId" :min="1" :precision="0" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.productName')" prop="productName">
          <el-input v-model="activityForm.productName" :placeholder="t('groupBuying.productNamePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.singlePrice')" prop="singlePrice">
          <el-input-number v-model="activityForm.singlePrice" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.groupPrice')" prop="groupPrice">
          <el-input-number v-model="activityForm.groupPrice" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.requiredQuantity')" prop="requiredQuantity">
          <el-input-number v-model="activityForm.requiredQuantity" :min="2" :max="100" :precision="0" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.validityHours')" prop="validityHours">
          <el-input-number v-model="activityForm.validityHours" :min="1" :max="168" :precision="0" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.startTime')" prop="startTime">
          <el-date-picker v-model="activityForm.startTime" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" :placeholder="t('groupBuying.startTimePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.endTime')" prop="endTime">
          <el-date-picker v-model="activityForm.endTime" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" :placeholder="t('groupBuying.endTimePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.status')" prop="status">
          <el-select v-model="activityForm.status">
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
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
.group-buying-container {
  padding: 20px;
}

.statistics-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-card.active {
  border-top: 3px solid #67c23a;
}

.stat-value {
  font-size: 28px;
  font-weight: bold;
  color: #303133;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-top: 5px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.table-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: 16px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>
