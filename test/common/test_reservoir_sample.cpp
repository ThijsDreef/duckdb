#include "catch.hpp"
#include "duckdb/common/types/data_chunk.hpp"
#include "duckdb/common/vector/flat_vector.hpp"
#include "duckdb/execution/reservoir_sample.hpp"
#include "test_exception_matcher.hpp"

#include <set>

using namespace duckdb; // NOLINT

TEST_CASE("A weighted reservoir sample can replace more rows of one chunk than it holds", "[sample]") {
	// large enough to leave the fast path at every vector size
	const idx_t sample_count = 1100;
	auto &allocator = Allocator::DefaultAllocator();
	ReservoirSample sample(allocator, sample_count, 42);
	DataChunk chunk;
	chunk.Initialize(allocator, {LogicalType::BIGINT});
	int64_t next_row = 0;
	auto add_chunk = [&]() {
		chunk.Reset();
		{
			auto writer = FlatVector::Writer<int64_t>(chunk.data[0], STANDARD_VECTOR_SIZE);
			for (idx_t i = 0; i < STANDARD_VECTOR_SIZE; i++) {
				writer.WriteValue(next_row++);
			}
		}
		chunk.CheckCardinality(STANDARD_VECTOR_SIZE);
		sample.AddToReservoir(chunk);
	};
	auto &weights = sample.base_reservoir_sample->reservoir_weights;
	while (weights.empty()) {
		// the sample switches to weighted sampling after at most FIXED_SAMPLE_SIZE * 60 rows
		REQUIRE(next_row <= FIXED_SAMPLE_SIZE * 60);
		add_chunk();
	}
	// keys near zero make every following row a replacement, so one chunk replaces each slot several times
	duckdb::vector<idx_t> slots;
	for (; !weights.empty(); weights.pop()) {
		slots.push_back(weights.top().second);
	}
	for (auto slot : slots) {
		weights.emplace(-std::numeric_limits<double>::min(), slot);
	}
	sample.base_reservoir_sample->SetNextEntry();
	add_chunk();

	std::set<int64_t> rows;
	for (auto result = sample.GetChunk(); result; result = sample.GetChunk()) {
		for (auto entry : result->data[0].Values<int64_t>()) {
			rows.insert(entry.GetValue());
		}
	}
	REQUIRE(rows.size() == sample_count);
}

namespace {

struct FailingAllocatorData : public PrivateAllocatorData {
	bool fail = false;
};

data_ptr_t FailingAllocate(PrivateAllocatorData *private_data, idx_t size) {
	if (private_data->Cast<FailingAllocatorData>().fail) {
		throw OutOfMemoryException("sample allocation failed");
	}
	return Allocator::DefaultAllocate(private_data, size);
}

} // namespace

TEST_CASE("A reservoir sample does not grow after its vacuum ran out of memory", "[sample]") {
	// below and above the size at which the capacity of the sample chunk stops scaling with the sample
	const idx_t sample_count = GENERATE(100, 5000);
	// before and after the switch to weighted sampling
	const bool weighted = GENERATE(false, true);
	CAPTURE(sample_count, weighted);

	auto allocator_data = make_uniq<FailingAllocatorData>();
	auto &fail = allocator_data->fail;
	Allocator allocator(FailingAllocate, Allocator::DefaultFree, Allocator::DefaultReallocate,
	                    std::move(allocator_data));
	ReservoirSample sample(allocator, sample_count, 42);
	DataChunk chunk;
	chunk.Initialize(Allocator::DefaultAllocator(), {LogicalType::BIGINT});
	int64_t next_row = 0;
	auto add_chunk = [&]() {
		chunk.Reset();
		{
			auto writer = FlatVector::Writer<int64_t>(chunk.data[0], STANDARD_VECTOR_SIZE);
			for (idx_t i = 0; i < STANDARD_VECTOR_SIZE; i++) {
				writer.WriteValue(next_row++);
			}
		}
		chunk.CheckCardinality(STANDARD_VECTOR_SIZE);
		sample.AddToReservoir(chunk);
	};
	while (sample.NumSamplesCollected() < sample_count ||
	       (weighted && sample.GetSamplingState() != SamplingState::RESERVOIR)) {
		add_chunk();
	}

	// run out of memory in the first vacuum
	fail = true;
	bool failed = false;
	while (!failed) {
		REQUIRE(next_row < 100000000);
		try {
			add_chunk();
		} catch (OutOfMemoryException &) {
			failed = true;
		}
	}
	REQUIRE((sample.GetSamplingState() == SamplingState::RESERVOIR) == weighted);

	// other threads keep adding rows until the query is cancelled
	const auto collected = sample.NumSamplesCollected();
	REQUIRE(collected > sample_count);
	for (idx_t i = 0; i < 100; i++) {
		REQUIRE_THROWS_MATCHES(
		    add_chunk(), std::exception,
		    ExceptionMatches(ExceptionType::OUT_OF_MEMORY, Catch::Contains("sample allocation failed")));
		REQUIRE(sample.NumSamplesCollected() == collected);
	}

	// the sample is still intact
	fail = false;
	add_chunk();
	std::set<int64_t> rows;
	for (auto result = sample.GetChunk(); result; result = sample.GetChunk()) {
		for (auto entry : result->data[0].Values<int64_t>()) {
			rows.insert(entry.GetValue());
		}
	}
	REQUIRE(rows.size() == sample_count);
}
