package com.metawebthree.groupbuying.application;

import java.math.BigDecimal;
import java.sql.Timestamp;
import java.time.LocalDateTime;
import java.util.List;

import org.springframework.stereotype.Service;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.transaction.annotation.Transactional;

import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.metawebthree.groupbuying.domain.model.GroupBuyActivityDO;
import com.metawebthree.groupbuying.domain.model.GroupBuyTeamDO;
import com.metawebthree.groupbuying.domain.model.GroupBuyOrderDO;
import com.metawebthree.groupbuying.domain.repository.GroupBuyActivityRepository;
import com.metawebthree.groupbuying.domain.repository.GroupBuyTeamRepository;
import com.metawebthree.groupbuying.domain.repository.GroupBuyOrderRepository;
import com.metawebthree.groupbuying.domain.ports.OrderPort;
import com.metawebthree.groupbuying.domain.ports.CatalogPort;
import com.metawebthree.common.generated.rpc.ProductDetailProto;
import com.metawebthree.common.security.PromotionOrderSigner;
import com.metawebthree.groupbuying.domain.ports.GroupBuyEventPort;

import lombok.extern.slf4j.Slf4j;

@Slf4j
@Service
public class GroupBuyApplicationService {
    private static final String STATUS_PENDING = "PENDING";
    private static final String STATUS_SUCCESS = "SUCCESS";
    private static final String STATUS_FAILED = "FAILED";
    private static final String STATUS_EXPIRED = "EXPIRED";
    private static final String STATUS_EXPIRING = "EXPIRING";
    private static final Integer ACTIVITY_STATUS_ACTIVE = 1;
    private static final Integer ACTIVITY_STATUS_INACTIVE = 0;

    private final GroupBuyActivityRepository activityRepository;
    private final GroupBuyTeamRepository teamRepository;
    private final GroupBuyOrderRepository orderRepository;
    private final OrderPort orderPort;
    private final GroupBuyEventPort eventPort;
    private final CatalogPort catalogPort;

    public GroupBuyApplicationService(
            GroupBuyActivityRepository activityRepository,
            GroupBuyTeamRepository teamRepository,
            GroupBuyOrderRepository orderRepository,
            OrderPort orderPort,
            GroupBuyEventPort eventPort,
            CatalogPort catalogPort) {
        this.activityRepository = activityRepository;
        this.teamRepository = teamRepository;
        this.orderRepository = orderRepository;
        this.orderPort = orderPort;
        this.eventPort = eventPort;
        this.catalogPort = catalogPort;
    }

    @Transactional
    public Long createActivity(String name, Long productId, String productName,
            BigDecimal singlePrice, BigDecimal groupPrice, Integer requiredQuantity,
            Integer validityHours, LocalDateTime startTime, LocalDateTime endTime) {
        if (name == null || name.isBlank() || singlePrice == null || groupPrice == null
                || singlePrice.signum() <= 0 || groupPrice.signum() <= 0
                || groupPrice.compareTo(singlePrice) > 0 || requiredQuantity == null || requiredQuantity < 2
                || validityHours == null || validityHours <= 0 || startTime == null || endTime == null
                || !startTime.isBefore(endTime)) {
            throw new IllegalArgumentException("Group-buy prices are invalid");
        }
        ProductDetailProto catalogProduct = catalogPort.getProductById(productId);
        if (singlePrice.compareTo(BigDecimal.valueOf(catalogProduct.getPrice())) > 0) {
            throw new IllegalArgumentException("Single price cannot exceed the catalog price");
        }
        Long activityId = IdWorker.getId();
        GroupBuyActivityDO activity = GroupBuyActivityDO.builder()
                .id(activityId)
                .activityName(name)
                .productId(productId)
                .skuId(catalogProduct.getSkuId())
                .skuCode(catalogProduct.getSku())
                .productName(catalogProduct.getName())
                .singlePrice(singlePrice)
                .groupPrice(groupPrice)
                .requiredQuantity(requiredQuantity)
                .currentQuantity(0)
                .status(ACTIVITY_STATUS_ACTIVE)
                .startTime(startTime)
                .endTime(endTime)
                .validityHours(validityHours)
                .build();
        activityRepository.save(activity);
        log.info("Group buy activity created: {}", activityId);
        return activityId;
    }

    @Transactional
    public Long createGroup(Long userId, Long activityId, Long shippingAddressId,
            String requestId, String remark) {
        validateOrderRequest(userId, shippingAddressId, requestId);
        GroupBuyActivityDO activity = activityRepository.findById(activityId);
        if (activity == null) {
            throw new IllegalArgumentException("Activity not found");
        }
        String idempotencyKey = "GROUP_BUY:CREATE:" + activityId + ":" + userId + ":" + requestId;
        String requestHash = requestHash(userId, activity.getProductId(), activity.getSkuId(),
                activity.getSkuCode(), shippingAddressId, activityId, activity.getGroupPrice(), idempotencyKey);
        GroupBuyTeamDO existingTeam = teamRepository.findByActivityIdAndLeaderIdAndRequestId(
                activityId, userId, requestId);
        if (existingTeam != null) {
            if (!requestHash.equals(existingTeam.getRequestHash())) {
                throw new IllegalArgumentException("Group-buy request ID was reused with different data");
            }
            return existingTeam.getId();
        }
        validateActivity(activity);
        validateCurrentCatalogPrice(activity);
        Long teamId = IdWorker.getId();
        GroupBuyTeamDO team = GroupBuyTeamDO.builder()
                .id(teamId)
                .activityId(activityId)
                .teamNo(String.valueOf(IdWorker.getId()))
                .leaderId(userId)
                .requestId(requestId)
                .requestHash(requestHash)
                .requiredQuantity(activity.getRequiredQuantity())
                .currentQuantity(1)
                .status(STATUS_PENDING)
                .expireTime(Timestamp.valueOf(LocalDateTime.now().plusHours(activity.getValidityHours())))
                .build();
        teamRepository.save(team);
        Long orderId = orderPort.createOrder(userId, activity.getProductId(),
                activity.getSkuId(), activity.getSkuCode(), 1, activity.getGroupPrice(),
                shippingAddressId, activityId, idempotencyKey, remark);
        try {
            team.setOrderId(orderId);
            teamRepository.update(team);
            GroupBuyOrderDO order = GroupBuyOrderDO.builder()
                    .id(IdWorker.getId())
                    .teamId(teamId)
                    .activityId(activityId)
                    .userId(userId)
                    .orderNo(String.valueOf(IdWorker.getId()))
                    .orderId(orderId)
                    .requestId(requestId)
                    .requestHash(requestHash)
                    .productId(activity.getProductId())
                    .skuId(activity.getSkuId())
                    .quantity(1)
                    .unitPrice(activity.getGroupPrice())
                    .totalAmount(activity.getGroupPrice())
                    .status(STATUS_PENDING)
                    .isLeader(true)
                    .build();
            orderRepository.save(order);
            activity.setCurrentQuantity(activity.getCurrentQuantity() + 1);
            activityRepository.update(activity);
            eventPort.publishGroupBuyCreated(teamId, activityId, userId);
            log.info("Group buy team created: {}, leader: {}", teamId, userId);
            return teamId;
        } catch (RuntimeException error) {
            compensateOrder(orderId, userId, "Group-buy team creation failed");
            throw error;
        }
    }

    @Transactional(noRollbackFor = GroupBuyTeamExpiredException.class)
    public Long joinGroup(Long userId, Long teamId, Long shippingAddressId,
            String requestId, String remark) {
        validateOrderRequest(userId, shippingAddressId, requestId);
        GroupBuyTeamDO team = teamRepository.findById(teamId);
        if (team == null) {
            throw new IllegalArgumentException("Team not found");
        }
        GroupBuyActivityDO activity = activityRepository.findById(team.getActivityId());
        if (activity == null) {
            throw new IllegalArgumentException("Group-buy activity not found");
        }
        GroupBuyOrderDO existingOrder = orderRepository.findByTeamIdAndUserId(teamId, userId);
        if (existingOrder != null) {
            String existingIdempotencyKey = "GROUP_BUY:JOIN:" + teamId + ":" + userId + ":" + requestId;
            String existingRequestHash = requestHash(userId, activity.getProductId(), activity.getSkuId(),
                    activity.getSkuCode(), shippingAddressId, activity.getId(), activity.getGroupPrice(),
                    existingIdempotencyKey);
            if (requestId.equals(existingOrder.getRequestId())
                    && existingRequestHash.equals(existingOrder.getRequestHash())) {
                return existingOrder.getOrderId();
            }
            throw new IllegalStateException("User already joined this group or reused the request ID with different data");
        }
        validateTeam(team);
        validateActivity(activity);
        validateCurrentCatalogPrice(activity);
        String idempotencyKey = "GROUP_BUY:JOIN:" + teamId + ":" + userId + ":" + requestId;
        String requestHash = requestHash(userId, activity.getProductId(), activity.getSkuId(),
                activity.getSkuCode(), shippingAddressId, activity.getId(), activity.getGroupPrice(), idempotencyKey);
        Long orderId = orderPort.createOrder(userId, activity.getProductId(),
                activity.getSkuId(), activity.getSkuCode(), 1, activity.getGroupPrice(),
                shippingAddressId, activity.getId(), idempotencyKey, remark);
        try {
            GroupBuyOrderDO order = GroupBuyOrderDO.builder()
                    .id(IdWorker.getId())
                    .teamId(teamId)
                    .activityId(activity.getId())
                    .userId(userId)
                    .orderNo(String.valueOf(IdWorker.getId()))
                    .orderId(orderId)
                    .requestId(requestId)
                    .requestHash(requestHash)
                    .productId(activity.getProductId())
                    .skuId(activity.getSkuId())
                    .quantity(1)
                    .unitPrice(activity.getGroupPrice())
                    .totalAmount(activity.getGroupPrice())
                    .status(STATUS_PENDING)
                    .isLeader(false)
                    .build();
            orderRepository.save(order);
            team.setCurrentQuantity(team.getCurrentQuantity() + 1);
            teamRepository.update(team);
            activity.setCurrentQuantity(activity.getCurrentQuantity() + 1);
            activityRepository.update(activity);
            eventPort.publishGroupBuyJoined(teamId, userId);
            if (team.getCurrentQuantity() >= team.getRequiredQuantity()) {
                team.setStatus(STATUS_SUCCESS);
                teamRepository.update(team);
                notifyTeamSuccess(team);
                eventPort.publishGroupBuySuccess(teamId, team.getOrderId());
            }
            log.info("User {} joined group {}", userId, teamId);
            return orderId;
        } catch (RuntimeException error) {
            compensateOrder(orderId, userId, "Group-buy join persistence failed");
            throw error;
        }
    }

    public List<GroupBuyActivityDO> getActiveActivities() {
        return activityRepository.findActiveActivities();
    }

    public GroupBuyTeamDO getTeamById(Long teamId) {
        return teamRepository.findById(teamId);
    }

    public List<GroupBuyOrderDO> getTeamOrders(Long teamId) {
        return orderRepository.findByTeamId(teamId);
    }

    public List<GroupBuyActivityDO> getActivitiesByStatus(Integer status) {
        return activityRepository.findByStatus(status);
    }

    private String requestHash(Long userId, Long productId, Long skuId, String skuCode,
            Long shippingAddressId, Long promotionId, BigDecimal unitPrice, String idempotencyKey) {
        return PromotionOrderSigner.fingerprint(new PromotionOrderSigner.Payload(
                userId, productId, skuId, skuCode, 1, shippingAddressId,
                "GROUP_BUY", promotionId, unitPrice, idempotencyKey, 0L));
    }

    private void validateCurrentCatalogPrice(GroupBuyActivityDO activity) {
        ProductDetailProto catalogProduct = catalogPort.getProductById(activity.getProductId());
        if (catalogProduct.getSkuId() != activity.getSkuId()
                || activity.getGroupPrice().compareTo(BigDecimal.valueOf(catalogProduct.getPrice())) > 0) {
            throw new IllegalStateException("Group-buy promotion is no longer valid for the current catalog price");
        }
    }

    private void validateOrderRequest(Long userId, Long shippingAddressId, String requestId) {
        if (userId == null || userId <= 0 || shippingAddressId == null || shippingAddressId <= 0
                || requestId == null || requestId.isBlank() || "null".equalsIgnoreCase(requestId)
                || requestId.length() > 128) {
            throw new IllegalArgumentException("User, shipping address and request ID are required");
        }
    }

    private void validateActivity(GroupBuyActivityDO activity) {
        if (activity == null) {
            throw new IllegalArgumentException("Activity not found");
        }
        if (!ACTIVITY_STATUS_ACTIVE.equals(activity.getStatus())) {
            throw new IllegalStateException("Activity is not active");
        }
        LocalDateTime now = LocalDateTime.now();
        if (now.isBefore(activity.getStartTime()) || now.isAfter(activity.getEndTime())) {
            throw new IllegalStateException("Activity is not within valid time range");
        }
    }

    private void compensateOrder(Long orderId, Long userId, String reason) {
        try {
            orderPort.cancelOrder(orderId);
        } catch (RuntimeException cancelError) {
            try {
                orderPort.refundOrder(orderId, userId, reason);
            } catch (RuntimeException refundError) {
                cancelError.addSuppressed(refundError);
                log.error("Unable to compensate group-buy order {}", orderId, cancelError);
            }
        }
    }

    @Scheduled(fixedDelayString = "${promotion.compensation.retry-delay-ms:30000}")
    @Transactional
    public void retryExpiredGroupBuyTeams() {
        Timestamp now = Timestamp.valueOf(LocalDateTime.now());
        for (GroupBuyTeamDO team : teamRepository.findExpiredPendingTeams(now)) {
            if (teamRepository.claimExpiry(team.getId(), now)) {
                processGroupBuyCompensation(team);
            }
        }
    }

    @Transactional
    public GroupBuyTeamDO retryGroupBuyCompensation(Long teamId) {
        GroupBuyTeamDO team = teamRepository.findById(teamId);
        if (team == null) {
            throw new IllegalArgumentException("Group-buy team not found");
        }
        Timestamp now = Timestamp.valueOf(LocalDateTime.now());
        if (!teamRepository.claimExpiry(teamId, now)) {
            throw new IllegalStateException("Group-buy team is not awaiting compensation");
        }
        return processGroupBuyCompensation(team);
    }

    public List<GroupBuyTeamDO> getPendingGroupBuyCompensations() {
        return teamRepository.findExpiredPendingTeams(Timestamp.valueOf(LocalDateTime.now()));
    }

    private GroupBuyTeamDO processGroupBuyCompensation(GroupBuyTeamDO team) {
        team.setStatus(STATUS_EXPIRING);
        try {
            expireTeam(team);
            team.setCompensationLastError("");
        } catch (RuntimeException error) {
            team.setStatus(STATUS_PENDING);
            team.setCompensationAttempts((team.getCompensationAttempts() == null ? 0 : team.getCompensationAttempts()) + 1);
            team.setCompensationLastError(error.getMessage() == null ? error.getClass().getSimpleName()
                    : error.getMessage().substring(0, Math.min(error.getMessage().length(), 2000)));
            teamRepository.update(team);
            log.error("Group-buy expiry compensation failed: {}", team.getId(), error);
        }
        return teamRepository.findById(team.getId());
    }

    private void expireTeam(GroupBuyTeamDO team) {
        List<GroupBuyOrderDO> orders = orderRepository.findByTeamId(team.getId());
        for (GroupBuyOrderDO order : orders) {
            try {
                orderPort.cancelOrder(order.getOrderId());
            } catch (RuntimeException cancelError) {
                orderPort.refundOrder(order.getOrderId(), order.getUserId(),
                        "Group-buy team expired before completion");
            }
            order.setStatus(STATUS_EXPIRED);
            orderRepository.update(order);
        }
        team.setStatus(STATUS_EXPIRED);
        team.setCompensationLastError("");
        teamRepository.update(team);
        eventPort.publishGroupBuyExpired(team.getId());
    }

    private void validateTeam(GroupBuyTeamDO team) {
        if (team == null) {
            throw new IllegalArgumentException("Team not found");
        }
        if (!STATUS_PENDING.equals(team.getStatus())) {
            throw new IllegalStateException("Team is not pending");
        }
        Timestamp now = Timestamp.valueOf(LocalDateTime.now());
        if (team.getExpireTime() != null && !team.getExpireTime().after(now)) {
            if (!teamRepository.claimExpiry(team.getId(), now)) {
                throw new IllegalStateException("Group-buy team expiry is already being processed");
            }
            team.setStatus(STATUS_EXPIRING);
            expireTeam(team);
            throw new GroupBuyTeamExpiredException("Team has expired and order compensation was processed");
        }
    }

    private void notifyTeamSuccess(GroupBuyTeamDO team) {
        List<GroupBuyOrderDO> orders = orderRepository.findByTeamId(team.getId());
        for (GroupBuyOrderDO order : orders) {
            order.setStatus(STATUS_SUCCESS);
            orderRepository.update(order);
        }
        log.info("Team {} completed successfully", team.getId());
    }
}