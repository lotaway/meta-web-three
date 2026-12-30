package com.metawebthree.user.application;

import com.metawebthree.user.domain.model.MemberAddress;
import com.metawebthree.user.domain.repository.MemberAddressRepository;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import java.util.List;

@Service
@RequiredArgsConstructor
public class MemberAddressApplicationService {

    private final MemberAddressRepository addressRepository;

    @Transactional
    public void addAddress(Long memberId, MemberAddress address) {
        validateId(memberId);
        validateAddress(address);
        address.setId(null);
        address.setMemberId(memberId);
        handleDefaultLogic(address);
        addressRepository.save(address);
    }

    @Transactional
    public void updateAddress(Long memberId, MemberAddress address) {
        validateId(memberId);
        validateAddress(address);
        validateId(address.getId());
        address.setMemberId(memberId);
        handleDefaultLogic(address);
        if (!addressRepository.updateForMember(address, memberId)) {
            throw new IllegalArgumentException("Address not found");
        }
    }

    public List<MemberAddress> listAddresses(Long memberId) {
        validateId(memberId);
        return addressRepository.findByMemberId(memberId);
    }

    public MemberAddress getAddressById(Long id, Long memberId) {
        validateId(id);
        validateId(memberId);
        return addressRepository.findByIdAndMemberId(id, memberId).orElse(null);
    }

    public void removeAddress(Long id, Long memberId) {
        validateId(id);
        validateId(memberId);
        if (!addressRepository.deleteByIdAndMemberId(id, memberId)) {
            throw new IllegalArgumentException("Address not found");
        }
    }

    private void handleDefaultLogic(MemberAddress address) {
        if (address.isDefaultStatus()) {
            addressRepository.clearDefaultStatus(address.getMemberId());
        }
    }

    private void validateAddress(MemberAddress address) {
        if (address == null || address.getName() == null || address.getPhoneNumber() == null) {
            throw new IllegalArgumentException("Address name and phone number are required");
        }
        Double latitude = address.getLatitude();
        Double longitude = address.getLongitude();
        if ((latitude == null) != (longitude == null)
                || latitude != null && (!Double.isFinite(latitude) || latitude < -90 || latitude > 90)
                || longitude != null && (!Double.isFinite(longitude) || longitude < -180 || longitude > 180)) {
            throw new IllegalArgumentException("Address coordinates must be a valid latitude/longitude pair");
        }
    }

    private void validateId(Long id) {
        if (id == null || id <= 0) {
            throw new IllegalArgumentException("Invalid address or member identity");
        }
    }
}
